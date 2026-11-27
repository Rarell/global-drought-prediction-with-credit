'''Build and reread (x, y) batches for CREDIT forecast models.

Turns a BatchForecastLenDataLoader into input and target tensors, writes
those samples to disk one at a time, and reads the cache back as a
dataloader that can be iterated more than once.
'''

from __future__ import annotations
 
import glob
import os
import time
from typing import Optional, Tuple, Iterable
 
import numpy as np

import torch

from credit.data import concat_and_reshape, reshape_only
from credit.transforms import load_transforms
from credit.forecast import load_forecasts

from credit.datasets.load_dataset_and_dataloader import BatchForecastLenDataLoader
from credit.datasets.era5_multistep_batcher import Predict_Dataset_Batcher

def _atomic_save(path: str, arr: np.ndarray) -> None:
    '''
    Write an array to path by saving a temporary file and then replacing path.

    Inputs:
    :param path: Destination .npy path.
    :param arr: Array to save.

    Outputs:
    :param result: None. path is either the finished file or absent.
    '''
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)  # a sample file is either complete or absent

def iter_credit_xy_batches(
    data_loader,
    device,
    ensemble_size: int = 1,
    flag_clamp: bool = False,
    clamp_min: Optional[float] = None,
    clamp_max: Optional[float] = None,
    only_first_step: bool = True,
) -> Iterator[Tuple["torch.Tensor", "torch.Tensor"]]:
    '''
    Yield (x, y) tensor pairs from a BatchForecastLenDataLoader.

    Builds x and y from the batch dict and does not call the model.
    Expects batch to contain forecast_step and x, and y, and uses
    x_surf, x_forcing_static, y_surf, and y_diag when those keys are present.

    Inputs:
    :param data_loader: BatchForecastLenDataLoader over a forecast dataset.
    :param device: Torch device the tensors are moved to.
    :param ensemble_size: Repeat each sample this many times on the batch axis. 1 leaves the batch unchanged.
    :param flag_clamp: Clamp x to clamp_min and clamp_max when True.
    :param clamp_min: Lower clamp bound used when flag_clamp is True.
    :param clamp_max: Upper clamp bound used when flag_clamp is True.
    :param only_first_step: When True, yield only batches whose forecast_step is 1.

    Outputs:
    :param batch: Each yield is the pair (x, y).
    '''
    for batch in data_loader:
        forecast_step = batch["forecast_step"].item()
 
        if only_first_step and forecast_step != 1:
            continue
 
        if "x_surf" in batch:
            x = concat_and_reshape(batch["x"], batch["x_surf"]).to(device).float()
        else:
            x = reshape_only(batch["x"]).to(device).float()
 
        if ensemble_size > 1:
            x = torch.repeat_interleave(x, ensemble_size, 0)
 
        if "x_forcing_static" in batch:
            x_forcing_batch = (
                batch["x_forcing_static"].to(device).permute(0, 2, 1, 3, 4).float()
            )
            if ensemble_size > 1:
                x_forcing_batch = torch.repeat_interleave(
                    x_forcing_batch, ensemble_size, 0
                )
            x = torch.cat((x, x_forcing_batch), dim=1)
 
        if "y_surf" in batch:
            y = concat_and_reshape(batch["y"], batch["y_surf"]).to(device).float()
        else:
            y = reshape_only(batch["y"]).to(device).float()
 
        if "y_diag" in batch:
            y_diag_batch = batch["y_diag"].to(device).permute(0, 2, 1, 3, 4)
            y = torch.cat((y, y_diag_batch), dim=1).to(device).float()
 
        if flag_clamp:
            x = torch.clamp(x, min=clamp_min, max=clamp_max)
 
        yield x, y

def build_sample_cache(
    xy_batches,
    cache_dir: str,
    tag: str = "",
    max_samples: Optional[int] = None,
    dtype: str = "float32",
    log_every: int = 10,
    verbose: bool = True,
) -> int:
    '''
    Write each sample from xy_batches to cache_dir as a pair of .npy files.

    Files are named {tag}{index:06d}_x.npy and _y.npy. Only one batch is
    held at a time. Parallel writers are safe when each uses a different tag.
    CachedXY reads the files back in sorted order.

    Inputs:
    :param xy_batches: Iterable of (x, y) tensors.
    :param cache_dir: Directory the sample files are written to. Created if needed.
    :param tag: Prefix on each filename, used to keep parallel writers apart.
    :param max_samples: Stop after this many samples. None writes every sample.
    :param dtype: Numpy dtype the saved arrays are cast to.
    :param log_every: Print a progress line every this many samples when verbose is True.
    :param verbose: Print progress when True.

    Outputs:
    :param n: Number of samples written.
    '''
    os.makedirs(cache_dir, exist_ok=True)
    n = 0
    t0 = time.time()
    for x, y in xy_batches:
        xn = x.detach().cpu().numpy().astype(dtype, copy=False)
        yn = y.detach().cpu().numpy().astype(dtype, copy=False)
        for j in range(xn.shape[0]):
            stem = os.path.join(cache_dir, f"{tag}{n:06d}")
            _atomic_save(stem + "_x.npy", xn[j])
            _atomic_save(stem + "_y.npy", yn[j])
            n += 1
            if verbose and n % log_every == 0:
                rate = (time.time() - t0) / n
                print(f"[build_sample_cache] {n} samples, {rate:.1f} s/sample")
            if max_samples is not None and n >= max_samples:
                return n
    if verbose:
        print(f"[build_sample_cache] done: {n} samples in {time.time() - t0:.0f} s")
    return n


def cache_samples(
        conf, 
        data_config, 
        forecasts, 
        batch_size, 
        rank, 
        world_size, 
        device, 
        number_of_subsets, 
        subset, 
        lead_time_periods, 
        ensemble_size, 
        flag_clamp, clamp_min, clamp_max
):
    '''
    Build a Predict_Dataset_Batcher for one forecast slice and cache its (x, y) samples.

    Inputs:
    :param conf: CREDIT configuration. save_loc sets the cache directory, and the transforms are loaded from it.
    :param data_config: Dataset paths and variable names from setup_data_loading.
    :param forecasts: Forecast initial times. Split when number_of_subsets is greater than 0.
    :param batch_size: Batch size of the dataset.
    :param rank: Rank passed to Predict_Dataset_Batcher.
    :param world_size: World size passed to Predict_Dataset_Batcher.
    :param device: Device passed to CreditXYBatches.
    :param number_of_subsets: How many slices to split forecasts into. 0 uses the full list.
    :param subset: Which slice to keep, as a 1-based index into the split. Also used as the cache filename tag.
    :param lead_time_periods: Lead times requested from the dataset.
    :param ensemble_size: Ensemble repeats passed to CreditXYBatches.
    :param flag_clamp: Clamp inputs when True.
    :param clamp_min: Lower clamp bound.
    :param clamp_max: Upper clamp bound.

    Outputs:
    :param result: None. Samples are written under conf["save_loc"]/cache.
    '''

    # Determine the forecasts based on the subset
    if number_of_subsets > 0 and subset >= 0:
        subsets = np.array_split(forecasts, number_of_subsets)
        forecasts = subsets[subset - 1]  # Select the subset based on subset_size
        # conf["predict"]["forecasts"] = forecasts
        # forecasts = load_forecasts(conf)
    print(conf["predict"]["forecasts"])
    # print(forecasts)

    # Load the dataset using the provided dataset_type
    # if dataset_type == 'training':
    #     dataset = load_dataset(config, rank=rank, world_size=world_size, is_train=True)
    # elif dataset_type == 'validation':
    #     dataset = load_dataset(config, rank=rank, world_size=world_size, is_train=False)
    # elif dataset_type == 'test':
    #     dataset = load_dataset(config, rank=rank, world_size=world_size, is_train=False, is_test = True)
    # Build the dataset
    dataset = Predict_Dataset_Batcher(
        varname_upper_air=data_config["varname_upper_air"],
        varname_surface=data_config["varname_surface"],
        varname_dyn_forcing=data_config["varname_dyn_forcing"],
        varname_forcing=data_config["varname_forcing"],
        varname_static=data_config["varname_static"],
        varname_diagnostic=data_config["varname_diagnostic"],
        filenames=data_config["all_ERA_files"],
        filename_surface=data_config["surface_files"],
        filename_dyn_forcing=data_config["dyn_forcing_files"],
        filename_forcing=data_config["forcing_files"],
        filename_static=data_config["static_files"],
        filename_diagnostic=data_config["diagnostic_files"],
        fcst_datetime=forecasts,
        lead_time_periods=lead_time_periods,
        history_len=data_config["history_len"],
        skip_periods=data_config["skip_periods"],
        transform=load_transforms(conf),
        sst_forcing=data_config["sst_forcing"],
        batch_size=batch_size,
        rank=rank,
        world_size=world_size,
    )

    # Load the dataloader
    # loader = load_dataloader(config, dataset, rank=rank, world_size=world_size, is_train=False)
    # Use a custom DataLoader so we get the len correct
    loader = BatchForecastLenDataLoader(dataset)

    # Construct an iterable loader that builds the input and output tensors
    loader = CreditXYBatches(
            loader, 
            device,
            ensemble_size = ensemble_size,
            flag_clamp = flag_clamp, clamp_min = clamp_min, clamp_max = clamp_max,
        )

    # Build the data cache to speed up future permutation importances
    build_sample_cache(
        loader,
        f'{conf["save_loc"]}/cache',
        f"{subset:02d}_",
        dtype = "float32",
        log_every = 10,
        verbose = True,
    )

 
class CreditXYBatches:
    '''
    Re-iterable wrapper around iter_credit_xy_batches.

    permutation_importance and gradient_sensitivity iterate their dataloader
    more than once. A plain generator would be exhausted after the first pass.
    __iter__ calls iter_credit_xy_batches again each time.

    With only_first_step True, one batch is yielded per forecast initialization,
    which is the case cache_batches=True in permutation_importance is meant for.
    With only_first_step False, every rollout step is yielded and the cached set is larger.

    Attributes:
    :param data_loader: BatchForecastLenDataLoader walked on each iteration.
    :param device: Device passed to iter_credit_xy_batches.
    :param ensemble_size: Ensemble repeats passed through on each iteration.
    :param flag_clamp: Whether inputs are clamped.
    :param clamp_min: Lower clamp bound.
    :param clamp_max: Upper clamp bound.
    :param only_first_step: When True, only forecast_step 1 is yielded.
    '''
 
    def __init__(
        self,
        data_loader,
        device,
        ensemble_size: int = 1,
        flag_clamp: bool = False,
        clamp_min: Optional[float] = None,
        clamp_max: Optional[float] = None,
        only_first_step: bool = True,
    ):
        '''
        Store the loader and the arguments forwarded to iter_credit_xy_batches.

        Inputs:
        :param data_loader: BatchForecastLenDataLoader to walk.
        :param device: Device the yielded tensors are moved to.
        :param ensemble_size: Repeat each sample this many times on the batch axis.
        :param flag_clamp: Clamp x when True.
        :param clamp_min: Lower clamp bound.
        :param clamp_max: Upper clamp bound.
        :param only_first_step: Yield only forecast_step 1 when True.

        Outputs:
        :param result: None.
        '''
        self.data_loader = data_loader
        self.device = device
        self.ensemble_size = ensemble_size
        self.flag_clamp = flag_clamp
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.only_first_step = only_first_step
 
    def __iter__(self):
        '''
        Start a new pass over the stored loader.

        Outputs:
        :param batches: Iterator of (x, y) pairs from iter_credit_xy_batches.
        '''
        return iter_credit_xy_batches(
            self.data_loader,
            self.device,
            ensemble_size=self.ensemble_size,
            flag_clamp=self.flag_clamp,
            clamp_min=self.clamp_min,
            clamp_max=self.clamp_max,
            only_first_step=self.only_first_step,
        )

 
class CachedXY:
    '''
    Re-iterable dataloader of (x, y) tensors read from a build_sample_cache directory.

    Attributes:
    :param x_files: Sorted paths of the cached input arrays.
    :param y_files: Matching target paths.
    :param batch_size: Number of samples stacked into each yielded batch.
    '''
 
    def __init__(self, cache_dir: str, batch_size: int = 1, pattern: str = "*"):
        '''
        Index the cached sample files.

        Inputs:
        :param cache_dir: Directory written by build_sample_cache.
        :param batch_size: Samples per yielded batch.
        :param pattern: Glob prefix matched before _x.npy. "*" reads every sample.

        Outputs:
        :param result: None.

        Raises FileNotFoundError when cache_dir contains no matching samples.
        '''
        self.x_files = sorted(glob.glob(os.path.join(cache_dir, pattern + "_x.npy")))
        self.y_files = [f[: -len("_x.npy")] + "_y.npy" for f in self.x_files]
        if not self.x_files:
            raise FileNotFoundError(f"No cached samples found in {cache_dir!r}")
        self.batch_size = batch_size
 
    @property
    def num_samples(self) -> int:
        '''
        Number of cached samples.

        Outputs:
        :param n: Length of x_files.
        '''
        return len(self.x_files)
 
    def __len__(self) -> int:
        '''
        Number of batches, rounded up so a partial final batch counts.

        Outputs:
        :param n_batches: Ceiling of num_samples divided by batch_size.
        '''
        return -(-len(self.x_files) // self.batch_size)
 
    def __iter__(self):
        '''
        Yield (x, y) tensors, one batch at a time, from the cached files.

        Outputs:
        :param batch: Each yield is a pair of torch tensors with shape (batch, ...).
        '''
 
        bs = self.batch_size
        for i in range(0, len(self.x_files), bs):
            xs = np.stack([np.load(f) for f in self.x_files[i:i + bs]])
            ys = np.stack([np.load(f) for f in self.y_files[i:i + bs]])
            yield torch.from_numpy(xs), torch.from_numpy(ys)
 