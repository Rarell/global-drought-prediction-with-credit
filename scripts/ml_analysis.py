'''Main script for conducting postprocessing analysis
after the CREDIT model is trained and predictions made.
Create figures to evaluate model performance, variability,
and examine case studies.
'''
import gc
import os, sys, warnings
import numpy as np
import pandas as pd
import multiprocessing as mp
import zarr
import imageio
import time
from tqdm import tqdm
from scipy import stats
from argparse import ArgumentParser
from datetime import datetime, timedelta
from netCDF4 import Dataset
from glob import glob
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib import colorbar as mcolorbar

from metric_calculations import calculate_metric, calculate_rpc, calculate_acc_in_space, calculate_rmse_in_space, load_lat_weights
from fd_calculations import calculate_climatology, calculate_sm_percentiles, calculate_sesr, calculate_fdii, christian_fd, yuan_fd
from data_loading import load_climatology, load_persistence, load_metrics
from temporal_bootstrapping import block_bootstrap_time_indices
from utils import subset_data, get_metric_information, new_sort
from plotting import (
    plot_metric,
    plot_violin, 
    make_score_cards, 
    make_comparison_map,
    make_anomaly_map, 
    make_comparison_subset_map, 
    make_anomaly_subset_map,
    make_metric_error_plots,
    make_histogram_scatter_plot,
    plot_metric_on_existing_figure,
    plot_map_on_existing_figure,
    plot_classification_metrics,
    plot_map,
    make_barplot,
    create_regional_boxes,
)

# Load zarr files in a similar method as zarr2 (there are currently errors without this)
zarr.config.set({'default_zarr_format': 2})            

# Define all currently supported subsets
subsets = ['nh', 'sh', 'tropics', 'africa', 'africa_nh', 'africa_sh', 'africa_tropics', 'conus', 'south central', 'sahel', 'congo', 'eastern', 'southern']

# Define all upper air and diagnostic variables (surface variables are the ones not included in these)
upper_air_variables = ['u', 'v', 'z', 'q_tot', 'q'] # q is to allow comparisons where the string is split by "_"
diagnostic_variables = ['ndvi', 'evi', 'lai', 'fpar', 'swvl1', 'swvl2', 'swvl3', 'swvl4', 'fdii1', 'fdii2', 'fdii3', 'fdii4', 'sesr', 'tp_30d']

# Define the variables skip in the analysis
skip_variables = ['time', 'latitude', 'longitude', 'forecast_step', 'datetime', 'time_new']

# Define the short name (used in nc files) for all the variables
short_names = {
    '200 mb u wind': 'u', '200_mb_u_wind': 'u', '500 mb u': 'u', '500_mb_u_wind': 'u',
    '200 mb v wind': 'u', '200_mb_v_wind': 'v', '500 mb v': 'u', '500_mb_v_wind': 'v',
    '200 mb geopotential': 'z', '200_mb_geopotential': 'z', '500 mb geopotential': 'z', '500_mb_geopotential': 'z',
    '200 mb total specific humidity': 'q_tot', '200_mb_total_specific_humidity': 'q_tot', 
    '500 mb total specific humidity': 'q_tot', '500_mb_total_specific_humidity': 'q_tot',
    'temperature': 'tair',
    'pressure': 'sp',
    'dewpoint': 'd2m',
    'precipitation': 'tp', 
    'precipitation_7day': 'tp_7d', '7 day precipitation': 'tp_7d',
    'precipitation_14day': 'tp_14d', '14 day precipitation': 'tp_14d',
    'precipitation_30day': 'tp_30d', '30 day precipitation': 'tp_30d',
    'evaporation': 'e',
    'potential evaporation': 'pev', 'potential_evaporation': 'pev',
    'evi': 'evi',
    'ndvi': 'ndvi',
    'lai': 'lai',
    'fpar': 'fpar',
    'high vegetation coverage': 'cvh', 'high_vegetation_coverage': 'cvh',
    'low vegetation coverage': 'cvl', 'low_vegetation_coverage': 'cvl',
    'radiation': 'ssr',
    'wind speed': 'ws', 'wind_speed': 'ws',
    'wind gusts': 'fg10', 'wind_gusts': 'fg10',
    'soil moisture 1': 'swvl1', 'soil_moisture_1': 'swvl1',
    'soil moisture 2': 'swvl2', 'soil_moisture_2': 'swvl2', 
    'soil moisture 3': 'swvl3', 'soil_moisture_3': 'swvl3',
    'soil moisture 4': 'swvl4', 'soil_moisture_4': 'swvl4',
    'fdii1': 'fdii1', 
    'fdii2': 'fdii2', 
    'fdii3': 'fdii3', 
    'fdii4': 'fdii4',
    'sesr': 'sesr'
}

# Define the path for each rotation
path_to_rotation = {
    0: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_00/',#conv_results/'
    1: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_01/',
    2: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_02/',
    3: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_03/',
    4: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_04/',
    5: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_05/',
    6: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_06/',
    7: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_07/',
    8: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_08/',
    9: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_09/',
    10: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_10/',
    11: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/rotation_11/',
    'single_run': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/one_experiment_run/',# '/ourdisk/hpc/ai2es/sedris/results/one_experiment_run/'
    # 'single_run': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/convT/',
    # 'single_run': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/upsampling/',
    # 'single_run': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/ps_no_phys/',
    # 'single_run': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/ps_phys/',
    'swin': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/vit_model/',
    'unet': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/unet_model/',
}

# Test years to load for each corresponding rotation
test_years = {
    0: [2023, 2024],
    1: [2001, 2002],
    2: [2003, 2004],
    3: [2005, 2006],
    4: [2007, 2008],
    5: [2009, 2010],
    6: [2011, 2012],
    7: [2013, 2014],
    8: [2015, 2016],
    9: [2017, 2018],
    10: [2019, 2020],
    11: [2021, 2022],
    'single_run': [2020, 2021],
    'unet': [2020, 2021],
    'swin': [2020, 2021],
}

def make_climatology_and_persistence_metrics(args, timestamp) -> None:
    '''
    Calculate performance metrics for climatology and persistence for one day/set of predictions
    and save them to .nc files

    Inputs:
    :param args: Dictionary of parser arguments specified at the terminal. 
                 --subset, --subset, --apply_mask, --data_path, --prediction_path and --single_experiment_run are key arguments for this analysis
    :param timestamp: Datetime describing the day the predictions are for
    '''

    # Obtain the path to a set of performance metric data that is known to exist
    path = path_to_rotation['single_run']
    forecast_length = 90 # Preset forecast length

    # For increased generality, determine the rotation from the timestamp
    for key in test_years.keys():
        if (timestamp.year in test_years[key]) & np.invert(key == 'single_run') & np.invert(key == 'unet') & np.invert(key == 'swin'):
            rot = key

    # Construct the filename for the climatology and persistence datasets
    base = '%04d-%02d-%02dT00Z.nc'%(timestamp.year, timestamp.month, timestamp.day)
    clim_filename = 'clim_%s'%base if args.subset is None else '%s_clim_%s'%(args.subset, base)
    persist_filename = 'persist_%s'%base if args.subset is None else '%s_persist_%s'%(args.subset, base)
    # print(clim_filename)

    if (os.path.exists('%s/climatology/rotation_%02d/%s'%(args.prediction_path, rot, clim_filename)) & 
        os.path.exists('%s/persistence/rotation_%02d/%s'%(args.prediction_path, rot, persist_filename))):
        # If the files exist already, then there is no need to run this again
        return

    # Initial list metrics; load in a test set of metrics that is known to exist
    metrics_initial = pd.read_csv('%s/forecasts/metrics/%04d-01-01T00Z.csv'%(path, 2020), sep = ',',
                                  header = 0, index_col = 0, nrows = forecast_length) # Read 90 rows for all forecasts 

    fh = metrics_initial['forecast_step']

    # Initialize the dataset
    climatology_metrics = {}
    persistence_metrics = {}
    print(timestamp)
    
    # Perform computations for each metric and variable
    for metric in metrics_initial.columns:
        if metric in skip_variables: # These include time and forecast_step, which is what the metrics are plotted against
            continue
        
        # Parse the metric into its individual parts
        metric_name, var_name, level = get_metric_information(metric)

        if (var_name == 'Overall') & (args.subset is not None):
            continue

        # print(metric, var_name, metric_name)
        # print('Working on ' + var_name + ' climatology and persistence predictions')# for: ' + (datetime(args.year, args.month, 1)+timedelta(days=day)).isoformat())

        # For overall variables, skip the climatology and persistence calculations (no variable to compare against)
        if var_name == 'Overall':
            climatology = None
            persistence = None

        # Climatology and persistence calculations
        else:
            # Obtain the type of data for the variable (i.e., which zarr file the true label is in)
            if var_name in diagnostic_variables:
                data_type = 'diagnostic'
            elif var_name in upper_air_variables:
                data_type = 'upper_air'
            else:
                data_type = 'surface'
            
            # Load in climatology and persistence predictions
            tmp_climatology = load_climatology(var_name, 
                                               timestamp.month, 
                                               timestamp.day, 
                                               Ndays = forecast_length, 
                                               level = level, 
                                               clim_year = timestamp.year,
                                               type = 'running', 
                                               path = args.data_path)
            tmp_persistence = load_persistence(var_name, 
                                               data_type, 
                                               timestamp.year, 
                                               timestamp.month, 
                                               timestamp.day, 
                                               Ndays = forecast_length, 
                                               level = level, 
                                               type = 'standard', 
                                               path = args.data_path)

            # Calculate the performance metric for climatology and persistence
            climatology = calculate_metric(tmp_climatology, 
                                           metric_name, 
                                           var_name, 
                                           timestamp.year, 
                                           timestamp.month, 
                                           timestamp.day, 
                                           data_type, 
                                           subset = args.subset,
                                           Ndays = forecast_length, 
                                           apply_mask = args.apply_mask,
                                           level = level, 
                                           path = args.data_path)
            persistence = calculate_metric(tmp_persistence, 
                                           metric_name, 
                                           var_name, 
                                           timestamp.year, 
                                           timestamp.month, 
                                           timestamp.day, 
                                           data_type, 
                                           subset = args.subset,
                                           Ndays = forecast_length, 
                                           apply_mask = args.apply_mask,
                                           level = level, 
                                           path = args.data_path)

            climatology = np.array(climatology)
            persistence = np.array(persistence)
            # climatology = np.stack(climatology, axis = 0)
            # climatology = np.nanmean(climatology, axis = 0)
            # persistence = np.stack(persistence, axis = 0)
            # persistence = np.nanmean(persistence, axis = 0)
        
        # Store the climatology and persistence metrics
        climatology_metrics[metric] = climatology
        persistence_metrics[metric] = persistence
        #print('Climatology: ', climatology)
        #print('Persistence: ', persistence)

    # Save the results to a .nc file
    with Dataset('%s/climatology/rotation_%02d/%s'%(args.prediction_path, rot, clim_filename), 'w') as nc:
        nc.createDimension('forecast_length', size = forecast_length)
        nc.createDimension('overall_length', size = 1)

        for key in climatology_metrics.keys():
            if len(key) < 5: # length of the key is less than 5 only when the metric_name is used
                             # (acc, rmse, mse, mae), i.e., for overall metrics, when var_name = None
                nc.createVariable(key, np.float64, ('overall_length', ))
                nc.variables[key][:] = climatology_metrics[key]
            else:
                # Create and write the metric information
                nc.createVariable(key, climatology_metrics[key].dtype, ('forecast_length', ))
                nc.variables[key][:] = climatology_metrics[key][:]

    with Dataset('%s/persistence/rotation_%02d/%s'%(args.prediction_path, rot, persist_filename), 'w') as nc:
        nc.createDimension('forecast_length', size = forecast_length)
        nc.createDimension('overall_length', size = 1)

        for key in persistence_metrics.keys():
            if len(key) < 5: # length of the key is less than 5 only when the metric_name is used
                             # (acc, rmse, mse, mae), i.e., for overall metrics, when var_name = None
                nc.createVariable(key, np.float64, ('overall_length', ))
                nc.variables[key][:] = persistence_metrics[key]
            else:
                # Create and write the metric information
                nc.createVariable(key, persistence_metrics[key].dtype, ('forecast_length', ))
                nc.variables[key][:] = persistence_metrics[key][:]


def calculate_metric_bootstrap(args):
    '''
    Block-bootstrap forecast skill for one output variable and write the metrics to csv.

    Loads the variable selected by args.variable_index, optionally applies the
    land and aridity masks and a regional subset, resamples the time axis with
    a block bootstrap, and scores ACC, MAE, MSE, and RMSE against the true labels.

    Inputs:
    :param args: Parser arguments. variable_index, subset, apply_mask, data_path, and single_experiment_run select the forecasts and the grid.

    Outputs:
    :param result: None. Metrics are written under the rotation's cache directory.
    '''
    from config import OUTPUT_VARIABLE_NAMES as var_names
    from metric_calculations import calculate_acc, calculate_mae, calculate_mse, calculate_rmse

    # Add FD labels to the list of var names so that they get processed into a single file as well...
    fd_labels = ['sesr', 'fdii1', 'fdii2', 'fdii3', 'fdii4', 'sesr_fd', 'sm_fd1', 'sm_fd2', 'sm_fd3', 'sm_fd4']
    for label in fd_labels:
        var_names.append(label)

    # var_ind = 1
    var = var_names[args.variable_index]

    alpha = 0.95
    
    # For increased generality, determine the rotation from the timestamp
    if args.single_experiment_run:
        if args.additional_model == "unet":
            rot = 'unet'
        elif args.additional_model == "vit":
            rot = 'swin'
        else:
            rot = 'single_run'
    else:
        for key in test_years.keys():
            if timestamp.year in test_years[key]:
                rot = key
    
    # Obtain the path to a set of performance metric data that is known to exist
    path = path_to_rotation[rot]
    forecast_length = 90 # Preset forecast length

    # Apply aridity and land-sea masks
    if args.apply_mask:
        # Load the masks
        # with Dataset('%s/aridity_mask.nc'%path, 'r') as nc:
        with Dataset('%s/aridity_mask_reduced.nc'%args.data_path, 'r') as nc:
            # ai_mask = nc.variables['aim'][:,:-1,:] # Note the aridity mask also masks out the oceans
            ai_mask = nc.variables['aim'][:]
        
        # with Dataset('%s/land.nc'%path, 'r') as nc:
        with Dataset('%s/land_reduced.nc'%args.data_path, 'r') as nc:
            # lsm_mask = nc.variables['lsm'][:,:-1,:] # Includes other sea points not in the aridity mask (e.g., Great Lakes)
            lsm_mask = nc.variables['lsm'][:]

    # Load the latitude weights
    latitude_weights, latitude, longitude = load_lat_weights(
        filename = "lat_and_lons.nc",
        path = args.data_path,
        subset = args.subset,
    )

    # Determine pressure level if needed
    var_name_parts = var.split('_')
    if var_name_parts[0] in upper_air_variables:
        var = f'{var_name_parts[0]}_{var_name_parts[1]}' if var_name_parts[0] == 'q' else var_name_parts[0]
        if var_name_parts[-1] == '200mb':
            level = 0
        elif var_name_parts[-1] == '500mb':
            level = 1
    else:
        level = None

    label = var if level is None else f'{var}_{level}'
    print(path)
    # Collect all the file names for the predictions
    # date_str = timestamp.strftime('%Y-%m-%dT%HZ')
    directories = glob('%s/forecasts/*'%(path), recursive = True)
    directories = np.sort(directories)[:-1] # Exclude the metrics directory
    directories = directories[:-5] # Exclude the forecasts outside the test years
    
    if os.path.exists(f"{path}/{label}_forecasts_{args.subset}.nc"):
        with Dataset(f"{path}/{label}_forecasts_{args.subset}.nc", "r") as nc:
            y_pred = nc.variables[var][:]
            pred_times_str = nc.variables["forecast_times"][:]

            T, forecast_length, I, J = y_pred.shape
            pred_times = np.empty((T, forecast_length), dtype = datetime)
            for t in range(T):
                for fh in range(forecast_length):
                    pred_times[t,fh] = datetime.fromisoformat(str(pred_times_str[t,fh]))
            
    else:
        y_pred = []
        pred_times = []
        for direct in tqdm(directories, desc = "Loading and subsetting dataset"):
            files = glob('%s/pred_*.nc'%(direct), recursive = True)

            files_sorted = new_sort(files)
        
            # Loop through predictions files
            forecast = []
            forecast_times = []
            for n, file in enumerate(files_sorted):
                # Load the predictions
                with Dataset(file, 'r') as nc:
                    time_pred = nc.variables['time'][:]
                    time_pred = datetime(1900,1,1) + timedelta(hours = time_pred.item())
                    forecast_times.append(time_pred)

                    # Load in data and subset it
                    if var in skip_variables:
                        # Skip the description variables
                        continue
                    else:
                        # Load data
                        dataset = nc.variables[var][:].squeeze() if level is None else nc.variables[var][:,level,:].squeeze()

                        # Apply mask
                        if args.apply_mask:
                            # Apply the masks
                            dataset = np.where(ai_mask == 1, dataset, np.nan)
                            dataset = np.where(lsm_mask == 1, dataset, np.nan)

                        if args.subset is not None:
                            # Subset data here to reduce RAM usage
                            dataset, _, _ = subset_data(dataset, latitude, longitude, args.subset)

                        forecast.append(dataset)
            
            pred_times.append(np.array(forecast_times)) # shape forecast_length
            y_pred.append(np.array(forecast)) # shape (forecast_length, I, J)

        pred_times = np.stack(pred_times) # shape (T, forecast_length)
        y_pred = np.stack(y_pred) # shape (T, forecast_length, I, J)
        print(pred_times.shape, y_pred.shape)

        with Dataset(f"{path}/{label}_forecasts_{args.subset}.nc", "w") as nc:
            T, forecast_length, I, J = y_pred.shape

            pred_times_str = np.empty((T, forecast_length), dtype = "U16")
            for t in range(T):
                for fh in range(forecast_length):
                    pred_times_str[t,fh] = pred_times[t,fh].isoformat()

            nc.createDimension("time", size = T)
            nc.createDimension("forecast_length", size = forecast_length)
            nc.createDimension("lat", size = I)
            nc.createDimension("lon", size = J)

            nc.createVariable("forecast_times", pred_times_str.dtype, ("time", "forecast_length"))
            nc.variables["forecast_times"][:] = pred_times_str[:]

            nc.createVariable(var, y_pred.dtype, ("time", "forecast_length", "lat", "lon"))
            nc.variables[var][:] = y_pred[:]
    
    # Load true labels
    print("Loading true labels")

    # Obtain the type of data for the variable (i.e., which zarr file the true label is in)
    if var in diagnostic_variables:
        data_type = 'diagnostic'
    elif var in upper_air_variables:
        data_type = 'upper_air'
    elif args.variable_index > 27:
        data_type = 'categorical'
    else:
        data_type = 'surface'
        
    root = [
        zarr.open_group('%s/%s.%04d.zarr/'%(args.data_path, data_type, test_years[rot][0])),
        zarr.open_group('%s/%s.%04d.zarr/'%(args.data_path, data_type, test_years[rot][1])),
        zarr.open_group('%s/%s.%04d.zarr/'%(args.data_path, data_type, test_years[rot][1]+1)),
    ]

    ytrue = np.concatenate([root[0][var][:], root[1][var][:], root[2][var][:]]) if level is None else np.concatenate([root[0][var][:,level,:], root[1][var][:,level,:], root[2][var][:,level,:]])
    times = [root[0]['time'][:], root[1]['time'][:], root[2]['time'][:]] 
    times = [pd.to_datetime(times[0]).to_numpy(dtype = datetime), pd.to_datetime(times[1]).to_numpy(dtype = datetime), pd.to_datetime(times[2]).to_numpy(dtype = datetime)]
    times = np.concatenate(times)

    if args.apply_mask:
        # Apply the masks
        ytrue = np.where(ai_mask == 1, ytrue, np.nan)
        ytrue = np.where(lsm_mask == 1, ytrue, np.nan)

    if args.subset is not None:
        # Subset true labels
        ytrue, _, _ = subset_data(ytrue, latitude, longitude, args.subset)

    # Apply temporal block bootstrapping for autocorrelation
    bootstrap_indices, _ = block_bootstrap_time_indices(
        y_pred.shape[0],
        n_resamples = 1000, 
        block_length = forecast_length, # block length equal to forecast length
        method = "circular",
        time_axis = 0,
    )

    var_metric = {} # 
    for t in tqdm(range(y_pred.shape[0]), desc = f"Calculating metrics"):
        # Construct the filename for performance metrics
        timestamp = pred_times[t,0]
        subset_filename = '%04d-%02d-%02dT00Z_%s_%s_block_bootstrap.csv'%(timestamp.year, timestamp.month, timestamp.day, label, args.subset)

        for metric_name in ['acc', 'rmse', 'mse', 'mae']:
            # var_metric[f'{metric_name}_{label}'] = []
            # var_metric[f'{metric_name}_high_{label}'] = []
            # var_metric[f'{metric_name}_low_{label}'] = []
            # var_metric_resample = []

            var_metric[f'{metric_name}_{label}'] = []
            var_metric[f'{metric_name}_{label}_high'] = []
            var_metric[f'{metric_name}_{label}_low'] = []

            resample_ind = bootstrap_indices[:,t]
            resample_ind = resample_ind[:,np.newaxis]
            resample_ind_pred = resample_ind.copy()
            resample_ind_pred[1] = t
            resample_ind = resample_ind[:, None] + np.arange(forecast_length)[None, :]

            if metric_name == 'acc':
                var_metric[f'{metric_name}_{label}'] = calculate_acc(y_pred[t,:], ytrue[t:t+forecast_length,:], 
                                                latitude_weights = latitude_weights, axis = (-1, -2))
                var_metric_resample = calculate_acc(y_pred[resample_ind_pred,:,:,:].squeeze(), ytrue[resample_ind,:,:].squeeze(), 
                                                latitude_weights = latitude_weights, axis = (-1, -2))
            # Calculate MAE
            elif metric_name == 'mae':
                var_metric[f'{metric_name}_{label}'] = calculate_mae(y_pred[t,:], ytrue[t:t+forecast_length,:], 
                                                latitude_weights = latitude_weights, axis = (-1, -2))
                var_metric_resample = calculate_mae(y_pred[resample_ind_pred,:,:,:].squeeze(), ytrue[resample_ind,:,:].squeeze(), 
                                                latitude_weights = latitude_weights, axis = (-1, -2))
            # Calculate MSE
            elif metric_name == 'mse':
                var_metric[f'{metric_name}_{label}'] = calculate_mse(y_pred[t,:], ytrue[t:t+forecast_length,:], 
                                                latitude_weights = latitude_weights, axis = (-1, -2))
                var_metric_resample = calculate_mse(y_pred[resample_ind_pred,:,:,:].squeeze(), ytrue[resample_ind,:,:].squeeze(), 
                                                latitude_weights = latitude_weights, axis = (-1, -2))
            # Calculate RMSE
            elif metric_name == 'rmse':
                var_metric[f'{metric_name}_{label}'] = calculate_rmse(y_pred[t,:], ytrue[t:t+forecast_length,:], 
                                                    latitude_weights = latitude_weights, axis = (-1, -2))
                var_metric_resample = calculate_rmse(y_pred[resample_ind_pred,:,:,:].squeeze(), ytrue[resample_ind,:,:].squeeze(), 
                                                latitude_weights = latitude_weights, axis = (-1, -2))

            # Resample variables should have shape (n_resample, forecast_length)
            var_metric[f'{metric_name}_{label}_high'], var_metric[f'{metric_name}_{label}_low'] = np.percentile(var_metric_resample, [100 * (1 + alpha) / 2, 100 * (1 - alpha) / 2], axis = 0)

        # Convert the dictionary to a pandas df to write to the same csv format as the original metric files
        metrics_df = pd.DataFrame(var_metric)

        # Write the metrics to csv files
        metrics_df.to_csv('%s/cache/%s/%s'%(path, args.subset, subset_filename), index = True, mode = 'w')

        # var_metric[f'{metric_name}_{label}'] = np.array(var_metric[f'{metric_name}_{label}']) # Shape (T, forecast_length)
        # var_metric_resample = np.array(var_metric_resample) # shape (T, n_sample, forecast_length)

        # var_metric[f'{metric_name}_high_{label}'], var_metric[f'{metric_name}_low_{label}'] = np.percentile(var_metric, [100 * (1 + alpha) / 2, 100 * (1 - alpha) / 2], axis = 1)

    # # Convert the dictionary to a pandas df to write to the same csv format as the original metric files
    # metrics_df = pd.DataFrame(var_metric)

    # # Write the metrics to csv files
    # metrics_df.to_csv('%s/forecasts/metrics/block_bootstrapped_%s'%(path, subset_filename), index = True)
        
    # Load all predictions (for one variable?)
    # Resample indices
    # Calculate metric for all samples
    # Write results with confidence intervals
    return


def make_subset_metrics(args, timestamp) -> None:
    '''
    Calculate performance metrics, same as what CREDIT performs, for individual subsetted regions for 
    one day/prediction set and save results to .csv files in the same format as the CREDIT files

    Inputs:
    :param args: Dictionary of parser arguments specified at the terminal. 
                 --subset, --apply_mask, --data_path and --single_experiment_run are key arguments for this analysis
    :param timestamp: Datetime describing the day the predictions are for
    '''

    # For increased generality, determine the rotation from the timestamp
    if args.single_experiment_run:
        if args.additional_model == "unet":
            rot = 'unet'
        elif args.additional_model == "vit":
            rot = 'swin'
        else:
            rot = 'single_run'
    else:
        for key in test_years.keys():
            if timestamp.year in test_years[key]:
                rot = key
    
    # Obtain the path to a set of performance metric data that is known to exist
    path = path_to_rotation[rot]
    forecast_length = 90 # Preset forecast length

    # Construct the filename for performance metrics
    subset_filename = '%04d-%02d-%02dT00Z_%s.csv'%(timestamp.year, timestamp.month, timestamp.day, args.subset)

    # Initial list metrics; load in a test set of metrics that is known to exist
    metrics_initial = pd.read_csv('%s/forecasts/metrics/%04d-01-01T00Z.csv'%(path, test_years[rot][0]), sep = ',',
    # metrics_initial = pd.read_csv('%s/forecasts/metrics/2020-01-01T00Z.csv'%(path_to_rotation[rot]), sep = ',',
                                  header = 0, index_col = 0, nrows = forecast_length) # Read 90 rows for all forecasts 

    fh = metrics_initial['forecast_step']

    # Obtain the path to the performance metric data
    path = path_to_rotation[rot]

    if os.path.exists('%s/forecasts/metrics/%s'%(path, subset_filename)):
        # If the files exist already, then there is no need to run this again
        return
    
    # Collect all the file names for the predictions
    date_str = timestamp.strftime('%Y-%m-%dT%HZ')
    files = glob('%s/forecasts/%s/pred_*.nc'%(path, date_str), recursive = True)

    files_sorted = new_sort(files)

    # Loop through predictions files
    y_pred = {}
    for n, file in enumerate(files_sorted):
        # Load the predictions
        fd_indices = False
        with Dataset(file, 'r') as nc:
            time_pred = nc.variables['time'][:]
            time_pred = datetime(1900,1,1) + timedelta(hours = time_pred.item())

            # Load in data and subset it
            y_pred[n] = {}
            for var in nc.variables.keys():
                if var in skip_variables:
                    # Skip the description variables
                    continue
                else:
                    y_pred[n][var] = nc.variables[var][:].squeeze()
                    # if (var == 'sesr') | ('fdii' in var):
                    #     fd_indices = True

    # Convert the dictionary from y_pred[forecast_day][variable_and_metric] (shape lat x lon) to dict[variable_and_metric] (shape of forecast_day, lat, lon)
    y_subset_pred = {}
    for var in y_pred[0].keys():
        y_subset_pred[var] = []
        for fh in y_pred.keys():
            # Get the variable and add it to a list
            y_subset_pred[var].append(y_pred[fh][var])

        # Convert the list to an array, which will stack along axis = 0 for shape forecast_day x lat x lon
        y_subset_pred[var] = np.array(y_subset_pred[var])

    # For each metric and variable, calculate the performance of y_pred for a subsetted region
    metrics_subset = {}

    # Add fd indices to the columns if needed so that they are calculated
    if fd_indices is True:
        print('Adding FD columns')
        metrics_initial['acc_sesr'] = 0; metrics_initial['acc_fdii1'] = 0; metrics_initial['acc_fdii2'] = 0; metrics_initial['acc_fdii3'] = 0; metrics_initial['acc_fdii4'] = 0
        metrics_initial['rmse_sesr'] = 0; metrics_initial['rmse_fdii1'] = 0; metrics_initial['rmse_fdii2'] = 0; metrics_initial['rmse_fdii3'] = 0; metrics_initial['rmse_fdii4'] = 0
        metrics_initial['mse_sesr'] = 0; metrics_initial['mse_fdii1'] = 0; metrics_initial['mse_fdii2'] = 0; metrics_initial['mse_fdii3'] = 0; metrics_initial['mse_fdii4'] = 0
        metrics_initial['mae_sesr'] = 0; metrics_initial['mae_fdii1'] = 0; metrics_initial['mae_fdii2'] = 0; metrics_initial['mae_fdii3'] = 0; metrics_initial['mae_fdii4'] = 0

    # Perform calculations for each metric and variable
    for metric in metrics_initial.columns:
        if metric in skip_variables: # These include time and forecast_step, which is what the metrics are plotted against
            continue
        
        # Parse the metric into its individual parts
        metric_name, var_name, level = get_metric_information(metric)

        if (var_name == 'Overall'):
            continue

        # Obtain the type of data for the variable (i.e., which zarr file the true label is in)
        if var_name in diagnostic_variables:
            data_type = 'diagnostic'
        elif var_name in upper_air_variables:
            data_type = 'upper_air'
        else:
            data_type = 'surface'

        # Reduce to 3D for upper air variables
        if level is not None:
            tmp = y_subset_pred[var_name][:,level,:,:]
        else:
            tmp = y_subset_pred[var_name]

        # Perform the metric calculation based on the subsetted region
        metric_calculation = calculate_metric(
            tmp, 
            metric_name, 
            var_name,
            timestamp.year, 
            timestamp.month, 
            timestamp.day, 
            data_type, 
            subset = args.subset, 
            Ndays = forecast_length, 
            apply_mask = args.apply_mask,
            level = level, 
            alpha = 0.95,
            path = args.data_path,
        )
        
        metric_calculation = np.array(metric_calculation)

        # Add the metric to the final dictionary
        metrics_subset[metric] = metric_calculation
        # metrics_subset[f"{metric}_high"] = metric_high
        # metrics_subset[f"{metric}_low"] = metric_low

    # Convert the dictionary to a pandas df to write to the same csv format as the original metric files
    metrics_subset_df = pd.DataFrame(metrics_subset)

    # Write the metrics to csv files
    metrics_subset_df.to_csv('%s/forecasts/metrics/%s'%(path, subset_filename), index = True)
    
    return


def add_fd_indices(
        direct, 
        sm, 
        sesr_all,
        dates_all, 
        one_year, 
        esr_means, 
        esr_stds, 
        mask
        ) -> None:
    '''
    Calculate flash drought (FD) indices (SESR, and FDII at multiple soil depths) and append them
    to a .nc prediction file, and identify FD

    Inputs:
    :param direct: Directory path to where the .nc files are located
    :param sm: Directory of soil moisture datasets
               Each key (1, 2, ...) is a depth level of soil moisture, 
               and has a list (one for each year) of time x lat x lon arrays of 
               SM for the respective depth
    :param sesr_all: Full array of SESR values
    :param dates_all: List/array of datetimes for all valid dates in the full dataset (i.e., in the SM time series)
    :param one_year: List/array of datetimes for one complete year
    :param esr_means: Array of climatological means of the evaporative stress ratio 
                      for grid point and day of year (np.ndarray with shape time x lat x lon)
    :param esr_stds: Array of climatological standard deviations of the evaporative stress ratio 
                     for grid point and day of year (np.ndarray with shape time x lat x lon)
    :param mask: Land-sea mask (0 for sea grids and 1 for land grid points)
    '''

    # Collect all the .nc files
    nc_files = glob('%s/pred_*.nc'%direct, recursive = True)

    # Initialize datasets that will be loaded from new files
    data = {}
    data['e'] = []; data['pev'] = []; data['swvl1'] = []; data['swvl2'] = []; data['swvl3'] = []; data['swvl4'] = []
    dates = []
    fd_indices_calculated = []

    # Load each .nc prediction file
    for file in new_sort(nc_files):
        # Load the prediction data
        with Dataset(file, 'r') as nc:
            # Determine if the FD indices have already been calculated for the .nc file
            if (
                ('sesr' in nc.variables.keys()) & 
                ('fdii1' in nc.variables.keys()) & 
                ('fdii2' in nc.variables.keys()) & 
                ('fdii3' in nc.variables.keys()) & 
                ('fdii4' in nc.variables.keys()) &
                ('sesr_fd' in nc.variables.keys()) &
                ('sm_fd1'  in nc.variables.keys()) & 
                ('sm_fd2'  in nc.variables.keys()) &
                ('sm_fd3'  in nc.variables.keys()) &
                ('sm_fd4'  in nc.variables.keys())
                ):
                fd_indices_calculated.append(True)
            else:
                fd_indices_calculated.append(False)

            # Load FD related variables
            data['e'].append(nc.variables['e'][:])
            data['pev'].append(nc.variables['pev'][:])
            data['swvl1'].append(nc.variables['swvl1'][:])
            data['swvl2'].append(nc.variables['swvl2'][:])
            data['swvl3'].append(nc.variables['swvl3'][:])
            data['swvl4'].append(nc.variables['swvl4'][:])
            
            # Date information
            date_tmp = nc.variables['time'][:]
            dates.append(datetime(1900,1,1) + timedelta(hours = int(date_tmp)))

    # Skip if FD indices were already calculated for all files
    # if np.nansum(fd_indices_calculated) == len(nc_files):
    #     print('All FD indices already calculated; skipping %s'%direct)
    #     return

    # Concenate loaded data into a single set of arrays
    data['e'] = np.concatenate(data['e'])
    data['pev'] = np.concatenate(data['pev'])
    data['swvl1'] = np.concatenate(data['swvl1'])
    data['swvl2'] = np.concatenate(data['swvl2'])
    data['swvl3'] = np.concatenate(data['swvl3'])
    data['swvl4'] = np.concatenate(data['swvl4'])
    dates = np.array(dates)

    # Calculate SESR
    data['sesr'] = calculate_sesr(data['e'], data['pev'], dates, esr_means, esr_stds, one_year)

    # Calculate SM percentiles
    smp1 = calculate_sm_percentiles(data['swvl1'], sm[1], dates, dates_all, mask = mask)
    smp2 = calculate_sm_percentiles(data['swvl2'], sm[2], dates, dates_all, mask = mask)
    smp3 = calculate_sm_percentiles(data['swvl2'], sm[3], dates, dates_all, mask = mask)
    smp4 = calculate_sm_percentiles(data['swvl3'], sm[4], dates, dates_all, mask = mask)

    # Calculate FDII
    data['fdii1'], _, _ = calculate_fdii(smp1, dates, apply_runmean = True, mask = mask)
    data['fdii2'], _, _ = calculate_fdii(smp2, dates, apply_runmean = True, mask = mask)
    data['fdii3'], _, _ = calculate_fdii(smp3, dates, apply_runmean = True, mask = mask)
    data['fdii4'], _, _ = calculate_fdii(smp4, dates, apply_runmean = True, mask = mask)

    # Identify FD
    data['sesr_fd'] = christian_fd(
        data['sesr'], 
        mask, 
        dates, 
        include_intensity = False,
        start_year = 2000, 
        end_year = 2024, 
        apply_runmean = True,
        sesr_sample = sesr_all,
        save_thresholds = False,
        years = None, 
        months = None, 
        days = None,
        sesr_threholds = None,
        verbose = True,
        )

    data['sm_fd1'] = yuan_fd(
        smp1, 
        mask, 
        dates, 
        include_intensity = False,
        apply_runmean = True, 
        smp_sample = None,
        years = None, 
        months = None, 
        days = None,
        verbose = True,
        )

    data['sm_fd2'] = yuan_fd(
        smp2, 
        mask, 
        dates, 
        include_intensity = False,
        apply_runmean = True, 
        smp_sample = None,
        years = None, 
        months = None, 
        days = None,
        verbose = True,
        )

    data['sm_fd3'] = yuan_fd(
        smp3, 
        mask, 
        dates, 
        include_intensity = False,
        apply_runmean = True, 
        smp_sample = None,
        years = None, 
        months = None, 
        days = None,
        verbose = True,
        )

    data['sm_fd4'] = yuan_fd(
        smp4, 
        mask, 
        dates, 
        include_intensity = False,
        apply_runmean = True, 
        smp_sample = None,
        years = None, 
        months = None, 
        days = None,
        verbose = True,
        )

    # Append the calculated FD variables
    for t, file in enumerate(new_sort(nc_files)):
        # If the FD indices for this .nc file have been made, skip this iteration
        # if fd_indices_calculated[t]:
        #     print('Continuing to next file')
        #     continue

        # Setup the data to be shape 1 x lat x lon, to mimic the variables in the original .nc files
        data_tmp = {}
        fd_indices = ['sesr', 'fdii1', 'fdii2', 'fdii3', 'fdii4', 'sesr_fd', 'sm_fd1', 'sm_fd2', 'sm_fd3', 'sm_fd4']
        T, I, J = data['e'].shape
        for key in fd_indices:
            data_tmp[key] = data[key][np.newaxis,t,:,:].astype(np.float32)
            # data_tmp[key] = np.zeros((1, I, J))
            # data_tmp[key][0,:,:] = data[key][t,:,:]

        # Append the FD indices to the .nc file 
        with Dataset(file, 'a') as nc:
            for key in fd_indices:
                print('Adding ', key)
                # Make the new variable
                if key not in nc.variables.keys():
                    nc.createVariable(key, data_tmp[key].dtype, ('time', 'latitude', 'longitude'))

                # If the variable already exists, this will overwrite existing data
                # (useful for making corrections if needed)
                nc.variables[key][:] = data_tmp[key][:]

            # nc.createVariable('sesr', data_tmp['sesr'].dtype, ('time', 'latitude', 'longitude'))
            # nc.createVariable('fdii1', data_tmp['fdii1'].dtype, ('time', 'latitude', 'longitude'))
            # nc.createVariable('fdii2', data_tmp['fdii2'].dtype, ('time', 'latitude', 'longitude'))
            # nc.createVariable('fdii3', data_tmp['fdii3'].dtype, ('time', 'latitude', 'longitude'))
            # nc.createVariable('fdii4', data_tmp['fdii4'].dtype, ('time', 'latitude', 'longitude'))

            # nc.variables['sesr'][:] = data_tmp['sesr'][:]
            # nc.variables['fdii1'][:] = data_tmp['fdii1'][:]
            # nc.variables['fdii2'][:] = data_tmp['fdii2'][:]
            # nc.variables['fdii3'][:] = data_tmp['fdii3'][:]
            # nc.variables['fdii4'][:] = data_tmp['fdii4'][:]


def make_fd_indices(args, rotations) -> None:
    '''
    Calculate and add flash drought (FD) indices (the standardized evaporative stress ratio [SESR], 
    and the flash drought intensity index [FDII] for all soil depths) to a set of model predictions
    (.nc files are appended with the indices)

    Inputs:
    :param args: Dictionary of parser arguments specified at the terminal. 
                 --nprocesses, --fd_task_number, and --single_experiment_run are key arguments for this analysis
    :param rotations: Rotation keys used to find prediction directories in path_to_rotation.
    '''

    # Define a few variables
    path_to_sm = '/ourdisk/hpc/ai2es/sedris/credit_datasets'
    days_per_year = 365 # daily data; this number can be adjusted for different temporal resolutions

    # All years in the time series
    all_years = np.arange(2001, 2025)
    N_leap_days = np.sum((all_years % 4) == 0) # Note datetimes follow the scheme of a leap day every 4 years, even if it isn't exactly correct
    T_full = (days_per_year * all_years.size) + N_leap_days

    # Construct datetime array of dates in the dataset
    date_initial = datetime(all_years[0], 1, 1)
    dates_all = np.array([date_initial + timedelta(days = t) for t in range(T_full)])

    # Load a land-sea mask; this is used to skip sea points can save computation time and resources
    with Dataset('%s/aridity_mask_reduced.nc'%path_to_sm ,'r') as nc:
        mask = nc.variables['aim'][:]

    print('Loading SM datasets')
    sm = {}
    sm[1] = []; sm[2] = []; sm[3] = []; sm[4] = [] # Initializing sm for different depths
    e = []
    pet = []
    sesr = []

    # Load a full soil moisture time series (required for percentile calculations)
    for y in all_years:
        print(y)
        root = zarr.open_group('%s/diagnostic.%04d.zarr'%(path_to_sm, y), mode = 'r')
        
        # Load SM at each depth as float32s to help conserve RAM usage
        sm[1].append(root['swvl1'][:].astype(np.float32))
        sm[2].append(root['swvl2'][:].astype(np.float32))
        sm[3].append(root['swvl3'][:].astype(np.float32)) 
        sm[4].append(root['swvl4'][:].astype(np.float32))

        # Load SESR as float 32s
        sesr.append(root['sesr'][:].astype(np.float32))

        # Load ET and PET to construct climatological means and standard deviations
        root_surf = zarr.open_group('%s/surface.%04d.zarr'%(path_to_sm, y), mode = 'r')
        e.append(root_surf['e'][:].astype(np.float32))
        pet.append(root_surf['pev'][:].astype(np.float32))
        # print('Size of each  is %f MB, totalling %f MB'%(sys.getsizeof(root['swvl1'][:].astype(np.float32))/1024/1024,
        #                                                  (sys.getsizeof(root['swvl1'][:].astype(np.float32)) + sys.getsizeof(root['swvl2'][:].astype(np.float32)) + sys.getsizeof(root['swvl3'][:].astype(np.float32)) + sys.getsizeof(root['swvl4'][:].astype(np.float32)) + sys.getsizeof(root_surf['e'][:].astype(np.float32)) + sys.getsizeof(root_surf['pev'][:].astype(np.float32)))/1024/1024))

    print('Concatenating')

    # Merge ET and PET into a single dataset each
    e = np.concatenate(e)
    pet = np.concatenate(pet)
    sesr = np.concatenate(sesr)
    # print('Total size: %f MB'%((sys.getsizeof(sm[1]) + sys.getsizeof(sm[2]) + sys.getsizeof(sm[3]) + sys.getsizeof(sm[4]) + sys.getsizeof(e) + sys.getsizeof(pet))/1024/1024))
    
    # Make the means and standard deviations for ESR
    print('Making climatologies')
    esr_means, esr_stds, one_year = calculate_climatology(e, pet, dates_all, days_per_year+1)

    # Clear some of the larger datasets
    del e, pet
    gc.collect()
    print('Collecting directories')

    # Grab the .nc prediction filenames
    if np.invert(args.single_experiment_run):
        all_direct = []
        # Collect directories of nc files for all rotations
        for rot in rotations:
            path = path_to_rotation[rot]
            all_direct.append(new_sort(glob('%s/forecasts/*Z'%path, recursive = True)))
        
        # Concatenate into a single list of directories
        all_direct = np.concatenate(all_direct)
    else:
        # Collect the directories with predictions
        path = path_to_rotation[rotations[0]]
        all_direct = new_sort(glob('%s/forecasts/*Z'%path, recursive = True))

    # print(np.sort(all_direct))

    if args.nprocesses > 1:
        # Set parameters for multiprocessing
        param_args = [(direct, sm, sesr, dates_all, one_year, esr_means, esr_stds, mask) for direct in new_sort(all_direct)]
        # param_args = [(direct) for direct in np.sort(all_direct)]

        # Add FD indices to .nc files with nprocesses processes
        with mp.Pool(args.nprocesses) as pool:
            data = pool.starmap(add_fd_indices, param_args)
            # data = pool.map(add_fd_indices, param_args)
    else:
        # If only 1 process, add FD indices one file at a time

        # If no task number is specified, process all files via loop
        if args.fd_task_number == -1:
            for direct in new_sort(all_direct):
                add_fd_indices(direct, 
                               sm, 
                               sesr,
                               dates_all, 
                               one_year, 
                               esr_means, 
                               esr_stds, 
                               mask)
        else:
            # If a task number is specified, divide the number of files to work on by 12
            # This is designed to work with SLURM's task ID system, to split the work
            # into twelve parts and allow multiprocessing without creating large strain
            # on the RAM (due to being split across several nodes instead of working on 1)

            # Divide the number directories to work on by 12
            Niter = 12
            Ntasks = len(all_direct)/Niter

            # Starting index of files to work on
            start_ind = int(Niter * args.fd_task_number)

            # Ending index of files to work on (note a special case for the last task)
            if (len(all_direct) - start_ind) < Niter:
                end_ind = len(all_direct)
            else:
                end_ind = int(Niter * (args.fd_task_number + 1))

            # Loop through directories for the specified task ID
            for direct in new_sort(all_direct)[start_ind:end_ind]:
                add_fd_indices(direct, 
                               sm, 
                               sesr,
                               dates_all, 
                               one_year, 
                               esr_means, 
                               esr_stds, 
                               mask)

    return


def make_variation_plots(args) -> None:
    '''
    Load in true and predicted data an examine analyze the variability of the predicted data

    Function creates a set of violin plots of climate anomalies and RPC for predicted
    variables and predicted variable anomalies as a function of lead time

    Inputs:
    :param args: Dictionary of parser arguments specified at the terminal. 
                 --apply_mask, --rotations, and --single_experiment_run are key arguments for this analysis
    '''
     # Variables and subsets to plot
    variables_to_plot = ['tp', 'tp_30d', 'e', 'pev', 'ndvi', 'evi', 'lai', 'fpar', 'd2m', 'tair',# 'sp',
                            'swvl1', 'swvl2', 'swvl3', 'swvl4']
    subsets = ['africa', 'sahel', 'congo', 'eastern', 'southern', 'africa_nh', 'africa_sh', 'africa_tropics', 'nh', 'sh', 'tropics', 'conus']

    # Initialize datasets
    true_datasets = {}
    true_subset_data = {}
    true_subset_anom_data = {}
    pred_datasets = {}
    rpc = {}
    rpc_anom = {}

    climatology = {}

    # Load land-sea and aridity mask if required
    if args.apply_mask:
        with Dataset('%s/land_reduced.nc'%args.data_path ,'r') as nc:
            mask_lsm = nc.variables['lsm'][:]

        with Dataset('%s/aridity_mask_reduced.nc'%args.data_path ,'r') as nc:
            mask_aim = nc.variables['aim'][:]

        mask = np.where((mask_lsm == 1) & (mask_aim == 1), 1, 0)

    # Load climatological means (for determining anomalies)
    root = zarr.open_group('%s/climatology.zarr'%(args.data_path), mode = 'r')
    # Load all variables in the climatology set
    for var in variables_to_plot:
        climatology[var] = root[var][:]

        # Apply the mask if necessary 
        # (this will carry over to all remaining datasets since NaN operated with anything else yields a NaN)
        if args.apply_mask:
            for t in range(climatology[var].shape[0]):
                climatology[var][t,:,:] = np.where(mask == 1, climatology[var][t,:,:], np.nan)
        T, I, J = climatology[var].shape
    times = root['time'][:]

    latitude_weights, _, _ = load_lat_weights(
        filename = "lat_and_lons.nc",
        path = args.data_path,
        subset = None,
    )

    # Initialize all the dictionary values to lists (one for each possible subset and variable)
    for sub in subsets:
        true_datasets[sub] = {}
        true_subset_data[sub] = {}
        true_subset_anom_data[sub] = {}
        pred_datasets[sub] = {}
        rpc[sub] = {}
        rpc_anom[sub] = {}

        for var in variables_to_plot:
            true_datasets[sub][var] = []
            true_subset_data[sub][var] = []
            true_subset_anom_data[sub][var] = []
            pred_datasets[sub][var] = []
            rpc[sub][var] = []
            rpc_anom[sub][var] = []
            # pred_datasets[sub][var] = np.ones((forecast_length, I, J)) * np.nan
    
    # Construct datetimes for one year (for extracting climatology dates)
    one_year = np.array([datetime.fromisoformat(date) for date in times])
    months_one_year = np.array([date.month for date in one_year])
    days_one_year = np.array([date.day for date in one_year])

    all_dates = []

    if args.single_experiment_run:
        years = np.arange(2020, 2022+1) # Add an extra year so further predictions into the next year are examined

    # Collect the true labels
    for y in years:
        print(y)
        # Open the zarr files
        root = zarr.open_group('%s/diagnostic.%04d.zarr'%(args.data_path, y), mode = 'r')
        root_surf = zarr.open_group('%s/surface.%04d.zarr'%(args.data_path, y), mode = 'r')

        # Collect lat and lon
        lat = root['latitude'][:,0]
        lon = root['longitude'][0,:]

        # Get datetime information to construct datetimes for all valid dates
        times = root['time'][:]
        dates = np.array([datetime.fromisoformat(date) for date in times])
        all_dates.append(dates)
        ind = []
        for date in dates:
            ind.append(np.where((date.month == months_one_year) & (date.day == days_one_year))[0][0])

        # Collect the data for each variables
        for var in variables_to_plot:
            variable = root[var][:] if var in diagnostic_variables else root_surf[var][:]

            # Determine the climate anomalies
            anom = variable - climatology[var][ind,:,:]

            # Add the data for each subset
            for sub in subsets:
                sub_data, _, _ = subset_data(anom, lat, lon, sub)
                sub_var, _, _ = subset_data(variable, lat, lon, sub)

                # Save the subset data in its gridded form for RPC calculations
                true_subset_data[sub][var].append(sub_var)
                true_subset_anom_data[sub][var].append(sub_data)

                # Spatial average to shape is (time)
                sub_data = np.nanmean(sub_data, axis = -1)
                sub_data = np.nanmean(sub_data, axis = -1)

                # Add to dataset
                true_datasets[sub][var].append(sub_data)
        
    # Construct the array of all valid datetimes
    all_dates = np.concatenate(all_dates)

    # Obtain the total number of datetimes in the rotation
    years_tmp = np.array([date.year for date in all_dates])
    ind_rotation = np.concatenate([np.where(year == years_tmp)[0] for year in years[:-1]])
    # print(all_dates[ind_rotation])

    # Concatenate the true datasets into arrays of time x lat x lon for each subset and variable
    for sub in subsets:
        for var in variables_to_plot:
            true_subset_data[sub][var] = np.concatenate(true_subset_data[sub][var])
            true_subset_anom_data[sub][var] = np.concatenate(true_subset_anom_data[sub][var])

    # Collect the directories of predictions to load
    if np.invert(args.single_experiment_run):
        all_direct = []
        # Collect directories of .nc files for all rotations in the single experiment run
        for rot in rotations:
            path = path_to_rotation[rot]
            all_direct.append(glob('%s/forecasts/*Z'%path, recursive = True))
        
        # Concatenate into a single list of directories
        all_direct = np.concatenate(all_direct)
    else:
        # Collect the directories with predictions
        path = path_to_rotation[rotations[0]]
        all_direct = glob('%s/forecasts/*Z'%path, recursive = True)
        
    # Collect the prediction datasets
    for direct in tqdm(new_sort(all_direct)):
        # Collect all the .nc files in a directory
        nc_files = glob('%s/pred_*.nc'%direct, recursive = True)

        # Initialize temperary dictionaries that will store information for each forecast step
        # This is done so that the final loaded data will have shape time x forecast_length rather than 
        # stack everything to a time*forecast_length shape
        tmp_variable = {}
        tmp_rpc = {}
        tmp_rpc_anom = {}
        for sub in subsets:
            tmp_variable[sub] = {}
            tmp_rpc[sub] = {}
            tmp_rpc_anom[sub] = {}
            for var in variables_to_plot:
                tmp_variable[sub][var] = []
                tmp_rpc[sub][var] = []
                tmp_rpc_anom[sub][var] = []

        # Load each .nc prediction file
        for file in new_sort(nc_files):
            # Load the prediction data
            with Dataset(file, 'r') as nc:
                lat = nc.variables['latitude'][:]
                lon = nc.variables['longitude'][:]

                # Load the forecast hour/lead time and convert to an index
                fh = nc.variables['forecast_hour'][:]
                fh = int(fh/24 - 1)

                # Date information for the currently loaded forecast
                date_tmp = nc.variables['time'][:]
                date = datetime(1900,1,1) + timedelta(hours = int(date_tmp))

                # Find the index for the corresponding climatology date
                ind = np.where((date.month == months_one_year) & (date.day == days_one_year))[0]

                # Find the index in the true labels that correspond to the current prediction
                ind_obs = np.where(date == all_dates)[0]
                # print(ind_obs)

                for var in variables_to_plot:
                    variable = nc.variables[var][0,:,:]

                    anom = variable - climatology[var][ind[0],:,:]
                    # for sub in subsets:
                    #     tmp = np.array([pred_datasets[sub][var][fh,:,:], anom])
                    #     pred_datasets[sub][var][fh,:,:] = np.nansum(tmp, axis = 0)
                    for sub in subsets:
                        # Subset the current anomalies and original dataset
                        sub_data, _, _ = subset_data(anom, lat, lon, sub)
                        sub_var, _, _ = subset_data(variable, lat, lon, sub)
                        # print(true_subset_data[sub][var].shape)

                        # Subset latitude weights
                        lat_weight_sub, _, _ = subset_data(latitude_weights, lat, lon, sub)
                        
                        # Calculate the Ratio of Principal Components (RPC) to compare variation 
                        # between original variables and anomalies
                        rpc_tmp = calculate_rpc(true_subset_data[sub][var][ind_obs[0],:,:], sub_var, latitude_weights = lat_weight_sub)
                        rpc_anom_tmp = calculate_rpc(true_subset_anom_data[sub][var][ind_obs[0],:,:], sub_data, latitude_weights = lat_weight_sub)

                        # Save the RPC information
                        tmp_rpc[sub][var].append(rpc_tmp)
                        tmp_rpc_anom[sub][var].append(rpc_anom_tmp)

                        # Spatial average anomalies to obtain shape forecast_length (after the loop is finished)
                        sub_data = np.nanmean(sub_data, axis = -1)
                        sub_data = np.nanmean(sub_data, axis = -1)

                        # Add to dataset
                        tmp_variable[sub][var].append(sub_data)

        # Convert the lists to arrays (shape forecast_length) and add them to the final datasets
        for sub in subsets:
            for var in variables_to_plot:
                tmp = np.array(tmp_variable[sub][var])
                rpc_tmp = np.array(tmp_rpc[sub][var])
                rpc_anom_tmp = np.array(tmp_rpc_anom[sub][var])
                pred_datasets[sub][var].append(tmp)#np.nanmean(tmp, axis = 0))
                rpc[sub][var].append(rpc_tmp)
                rpc_anom[sub][var].append(rpc_anom_tmp)

    # For each variable subset, make a trio of figures to examine model variability performance
    for var in variables_to_plot:
        for sub in subsets:
            # Ensure all datasets are arrays for plotting
            true_datasets[sub][var] = np.concatenate(true_datasets[sub][var])[ind_rotation]
            pred_datasets[sub][var] = np.array(pred_datasets[sub][var])
            rpc[sub][var] = np.array(rpc[sub][var])
            rpc_anom[sub][var] = np.array(rpc_anom[sub][var])
            # pred_datasets[sub][var] = pred_datasets[sub][var]/len(all_direct)
            # pred_datasets[sub][var], _, _ = subset_data(pred_datasets[sub][var], lat, lon, sub)

            # Nfor, I, J = pred_datasets[sub][var].shape

            # true_datasets[sub][var] = np.nanmean(true_datasets[sub][var], axis = 0).flatten()
            # pred_datasets[sub][var] = pred_datasets[sub][var].reshape(Nfor, I*J)

            # Ensure all datasets are the correct shape
            print(var, sub)
            print(true_datasets[sub][var].shape)
            print(pred_datasets[sub][var].shape)
            print(rpc[sub][var].shape)
            print(rpc_anom[sub][var].shape)
            
            # Make savename, and violin plots plots
            savename = 'violin_plot_%s_%s.png'%(sub, var)
            plot_violin(true_datasets[sub][var], pred_datasets[sub][var], 
                        var, path = args.figure_path, savename = savename)

            # Make the RPC plots for the original variables
            savename = 'rpc_plot_%s_%s.png'%(sub, var)
            plot_metric(rpc[sub][var], 
                        np.arange(1, rpc[sub][var].shape[1] + 1), 
                        'rpc', 
                        var, 
                        climatology = None, 
                        persistence = None,
                        month = None, 
                        year = None, 
                        add_variation = True,
                        path = args.figure_path, 
                        savename = savename)
            
            # Make the RPC plots for the anomalies
            savename = 'rpc_plot_%s_%s_anom.png'%(sub, var)
            plot_metric(rpc_anom[sub][var], 
                        np.arange(1, rpc[sub][var].shape[1] + 1), 
                        'rpc', 
                        var, 
                        climatology = None, 
                        persistence = None,
                        month = None, 
                        year = None, 
                        add_variation = True,
                        path = args.figure_path, 
                        savename = savename)


def make_case_study_plots(
        args, 
        variable, 
        case_study_start, 
        case_study_end, 
        pred_path, 
        verbose = True
        ) -> None:
    '''
    Create a set of figures for a case study for each forecast step in a model prediction. Turn figures into a .gif video

    Inputs:
    :param args: Dictionary of parser arguments defined in the terminal
                 For this function, important arguments are --variable, --subset --apply_mask, --data_path, and --figure_path
    :param variable: Name of the variable the case study is made for (must be a key in short_names)
    :param case_study_start: Datetime of the starting date in the case study
    :param case_study_end: Datetime of the ending date of the case study
    :param pred_path: Directory path pointing to forecasts directory (where the predictions are stored)
    :param verbose: Boolean; Output progress at various points in the function
    '''

    # Determine the short name (name used in zarr and nc files) of the variable
    sname = short_names[variable.lower()]

    # Clarify plotting name if upper air variables are used
    if (('200 mb' in args.variable) | ('200_mb' in args.variable)) & ('u' in args.variable.lower()):
        plot_sname = '200 mb ' + sname
    elif (('500 mb' in args.variable) | ('500_mb' in args.variable)) & ('u' in args.variable.lower()):
        plot_sname = '500 mb ' + sname
    elif (('200 mb' in args.variable) | ('200_mb' in args.variable)) & ('v' in args.variable.lower()):
        plot_sname = '200 mb ' + sname
    elif (('500 mb' in args.variable) | ('500_mb' in args.variable)) & ('v' in args.variable.lower()):
        plot_sname = '500 mb ' + sname
    elif (('200 mb' in args.variable) | ('200_mb' in args.variable)) & ('geopotential' in args.variable.lower()):
        plot_sname = '200 mb ' + sname
    elif (('500 mb' in args.variable) | ('500_mb' in args.variable)) & ('geopotential' in args.variable.lower()):
        plot_sname = '500 mb ' + sname
    elif (('200 mb' in args.variable) | ('200_mb' in args.variable)) & ('humidity' in args.variable.lower()):
        plot_sname = '200 mb ' + sname
    elif (('500 mb' in args.variable) | ('500_mb' in args.variable)) & ('humidity' in args.variable.lower()):
        plot_sname = '500 mb ' + sname
    else:
        plot_sname = sname

    # Collect type of true labels
    if sname in diagnostic_variables:
        data_type = 'diagnostic'
    elif sname in upper_air_variables:
        data_type = 'upper_air'
    else:
        data_type = 'surface'

    # Load the true labels
    root = zarr.open('%s/%s.%04d.zarr/'%(args.data_path, data_type, case_study_start.year))
    y_true = root[sname][:]
    lat = root['latitude'][:]
    lon = root['longitude'][:]
    times = root['time'][:]
    times = pd.to_datetime(times).to_numpy(dtype = datetime)

    # In the event the case study extends into the following year
    if case_study_end.year > case_study_start.year:
        # If the predictions extend into the next year, load the next year of data to use for predictions
        root_new = zarr.open_group('%s/%s.%04d.zarr/'%(args.data_path, data_type, case_study_end.year))
        y_true_new = root_new[sname][:]
        times_new = root_new['time'][:]
        times_new = pd.to_datetime(times_new).to_numpy(dtype = datetime)
        
        # Concatenate the new year of data onto the current year
        y_true = np.concatenate([y_true, y_true_new])
        times = np.concatenate([times, times_new])

    # Collect climatology means
    clim_root = zarr.open('%s/climatology.zarr/'%args.data_path)
    climatology = clim_root[sname][:]

    # Select the level for upper air variables
    if ('200 mb' in variable) | ('200_mb' in variable):
        y_true = y_true[:,0,:,:]
        climatology = climatology[:,0,:,:]
    elif ('500 mb' in variable) | ('500_mb' in variable):
        y_true = y_true[:,1,:,:]
        climatology = climatology[:,1,:,:]

    # Reverse the lattitude (so the maps appears the right way up)
    lat = lat[::-1, :]
    
    # Collect the prediction files for the case study
    files = glob('%s/forecasts/%04d-%02d-%02dT00Z/pred_*.nc'%(pred_path, 
                                                              case_study_start.year, 
                                                              case_study_start.month, 
                                                              case_study_start.day), recursive = True)
    
    # Make the error in space maps (i.e., maps of RMSE and ACC)
    if verbose:  
        print('Making error map')
    make_metric_error_plots(y_true, 
                            files, 
                            times, 
                            lat, 
                            lon, 
                            sname, 
                            plot_sname, 
                            args.subset, 
                            variable, 
                            args.apply_mask, 
                            args.data_path, 
                            args.figure_path)

    # Loop through predictions
    for file in new_sort(files):
        # Load model predictions
        with Dataset(file, 'r') as nc:
            fh = nc.variables['forecast_hour'][:]
            time_pred = nc.variables['time'][:]
            time_pred = datetime(1900,1,1) + timedelta(hours = time_pred.item())
            # Select upper air level if necessary
            if ('200 mb' in args.variable) | ('200_mb' in args.variable):
                y_pred = nc.variables[sname][0,0,:,:]
            elif ('500 mb' in args.variable) | ('500_mb' in args.variable):
                y_pred = nc.variables[sname][0,1,:,:]
            else:
                y_pred = nc.variables[sname][0,:,:]

        # Find the corresponding true label
        time_ind = np.where(time_pred == times)[0]
        y = y_true[time_ind[0],:,:]
        if time_ind[0] > 366: # For some case studies, this may be Jan - March of the next year,
                                # so the index will need to be reduced 365/366 to fit in the valid 
                                # climatology indices
            time_ind[0] = time_ind[0] - 366 if (case_study_start.year % 4) == 0 else time_ind[0] - 365

        clim_pred = climatology[time_ind[0],:,:]

        if verbose:
            print('Making figure for', time_pred.isoformat())
        # Make case study plots for the globe
        if args.subset is not None:
            # Make the maps of the variables
            make_comparison_subset_map(y, 
                                       y_pred, 
                                       clim_pred, 
                                       lat, 
                                       lon, 
                                       time_pred, 
                                       args.subset,
                                       var_name = plot_sname, 
                                       forecast_hour = fh, 
                                       path = args.figure_path, 
                                       savename = '%s_%s_forecast_hour_%04d.png'%(args.subset, variable, fh))
            figure_fns = '%s_%s_forecast_hour_*.png'%(args.subset, variable)

            # Determine climate anomalies
            y_anom = y - clim_pred
            y_pred_anom = y_pred - clim_pred

            # Make the climate anomaly maps
            make_anomaly_subset_map(y_anom, 
                                    y_pred_anom, 
                                    lat, 
                                    lon, 
                                    time_pred, 
                                    args.subset,
                                    var_name = plot_sname, 
                                    forecast_hour = fh,
                                    path = args.figure_path, 
                                    savename = '%s_%s_anomaly_forecast_hour_%04d.png'%(args.subset, variable, fh))
            anomaly_figure_fns = '%s_%s_anomaly_forecast_hour_*.png'%(args.subset, variable)

            # Apply masks if necessary (removes redundant points from scatterplot and histogram calculations)
            if args.apply_mask:
                # with Dataset('%s/aridity_mask.nc'%args.data_path, 'r') as nc:
                with Dataset('%s/aridity_mask_reduced.nc'%args.data_path, 'r') as nc:
                    # ai_mask = nc.variables['aim'][:,:-1,:] # Note the aridity mask also masks out the oceans
                    ai_mask = nc.variables['aim'][:]
                
                # with Dataset('%s/land.nc'%args.data_path, 'r') as nc:
                with Dataset('%s/land_reduced.nc'%args.data_path, 'r') as nc:
                    # lsm_mask = nc.variables['lsm'][:,:-1,:] # Includes other sea points not in the aridity mask (e.g., Great Lakes)
                    lsm_mask = nc.variables['lsm'][:]

                # Apply the masks
                y_pred = np.where(ai_mask == 1, y_pred, np.nan)
                y_pred = np.where(lsm_mask == 1, y_pred, np.nan)

                y = np.where(ai_mask == 1, y, np.nan)
                y = np.where(lsm_mask == 1, y, np.nan)

            # Subset data
            y_pred, _, _ = subset_data(y_pred, lat[:,0], lon[0,:], args.subset)
            y, _, _ = subset_data(y, lat[:,0], lon[0,:], args.subset)

            # Make histograms and scatterplots
            make_histogram_scatter_plot(y, 
                                        y_pred, 
                                        plot_sname, 
                                        fh/24, #max_counts = 60,
                                        path = args.figure_path, 
                                        savename = '%s_%s_2d_histogram_forecast_hour_%04d.png'%(args.subset, variable, fh))
            histogram_figure_fns = '%s_%s_2d_histogram_forecast_hour_*.png'%(args.subset, variable)

        # Make case study plots for a specified subset region
        else:
            # Make the maps of the variables
            make_comparison_map(y, 
                                y_pred, 
                                clim_pred, 
                                lat, 
                                lon, 
                                time_pred,
                                var_name = plot_sname, 
                                forecast_hour = fh,
                                path = args.figure_path, 
                                savename = '%s_forecast_hour_%04d.png'%(variable, fh))
            figure_fns = '%s_forecast_hour_*.png'%variable

            # Determine climate anomalies
            y_anom = y - clim_pred
            y_pred_anom = y_pred - clim_pred

            # Make the climate anomaly maps
            make_anomaly_map(y_anom, 
                             y_pred_anom, 
                             lat, 
                             lon, 
                             time_pred,
                             var_name = plot_sname, 
                             forecast_hour = fh,
                             path = args.figure_path, 
                             savename = '%s_anomaly_forecast_hour_%04d.png'%(variable, fh))
            anomaly_figure_fns = '%s_anomaly_forecast_hour_*.png'%(variable)
            
            # Apply masks if necessary (removes redundant points from scatterplot and histogram calculations)
            if args.apply_mask:
                # with Dataset('%s/aridity_mask.nc'%args.data_path, 'r') as nc:
                with Dataset('%s/aridity_mask_reduced.nc'%args.data_path, 'r') as nc:
                    # ai_mask = nc.variables['aim'][:,:-1,:] # Note the aridity mask also masks out the oceans
                    ai_mask = nc.variables['aim'][:]
                
                # with Dataset('%s/land.nc'%args.data_path, 'r') as nc:
                with Dataset('%s/land_reduced.nc'%args.data_path, 'r') as nc:
                    # lsm_mask = nc.variables['lsm'][:,:-1,:] # Includes other sea points not in the aridity mask (e.g., Great Lakes)
                    lsm_mask = nc.variables['lsm'][:]

                # Apply the masks
                y_pred = np.where(ai_mask == 1, y_pred, np.nan)
                y_pred = np.where(lsm_mask == 1, y_pred, np.nan)

                y = np.where(ai_mask == 1, y, np.nan)
                y = np.where(lsm_mask == 1, y, np.nan)
            
            # Make histograms and scatterplot
            make_histogram_scatter_plot(y, 
                                        y_pred, 
                                        plot_sname, 
                                        fh/24, #max_counts = 300,
                                        path = args.figure_path, 
                                        savename = '%s_2d_histogram_forecast_hour_%04d.png'%(variable, fh))
            histogram_figure_fns = '%s_2d_histogram_forecast_hour_*.png'%(variable)
        
    #  Collect all the newly created figures filenames and turm them into a sorted list
    images = []
    figures = glob('%s/%s'%(args.figure_path, figure_fns), recursive = True)
    figures = np.sort(figures)
    for figure in figures:
        images.append(imageio.imread(figure))

    histogram_images = []
    figures = glob('%s/%s'%(args.figure_path, histogram_figure_fns), recursive = True)
    figures = np.sort(figures)
    for figure in figures:
        histogram_images.append(imageio.imread(figure))

    anomaly_images = []
    figures = glob('%s/%s'%(args.figure_path, anomaly_figure_fns), recursive = True)
    figures = np.sort(figures)
    for figure in figures:
        anomaly_images.append(imageio.imread(figure))

    # Convert the list of figures into gifs
    sname = '%s_gif.mp4'%variable if args.subset is None else '%s_%s_gif.mp4'%(args.subset, variable)
    imageio.mimsave('%s/%s'%(args.figure_path, sname), images, format = 'FFMPEG')

    sname = '%s_histogram_gif.mp4'%variable if args.subset is None else '%s_%s_histogram_gif.mp4'%(args.subset, variable)
    imageio.mimsave('%s/%s'%(args.figure_path, sname), histogram_images, format = 'FFMPEG')

    sname = '%s_anomaliy_gif.mp4'%variable if args.subset is None else '%s_%s_anomaly_gif.mp4'%(args.subset, variable)
    imageio.mimsave('%s/%s'%(args.figure_path, sname), anomaly_images, format = 'FFMPEG')


def _determine_classification_metrics(true, pred, metrics_ts, metrics_space, fd_label, leniency = None, latitude_weights = 1, block_bootstrap = False, alpha = None):
    '''
    Calculate flash-drought classification metrics and store them in the given dictionaries.

    Inputs:
    :param true: True event field. Values at or above 1 are events.
    :param pred: Predicted event field, same shape as true.
    :param metrics_ts: Dictionary of time-series metrics. Updated in place.
    :param metrics_space: Dictionary of spatial metrics. Updated in place when block_bootstrap is False.
    :param fd_label: Prefix used for the keys written into the dictionaries.
    :param leniency: Number of time steps around each time that still count as a hit. None requires an exact time match.
    :param latitude_weights: Weights multiplied into the contingency counts. Scalar 1 leaves them unweighted.
    :param block_bootstrap: When True, store percentile bounds in metrics_ts instead of a single series.
    :param alpha: Confidence level used for those percentile bounds. Required when block_bootstrap is True.

    Outputs:
    :param result: None. metrics_ts and metrics_space are updated in place.
    '''

    if block_bootstrap & (alpha is None):
        raise("alpha must be sepcified if bootstrapped samples are provided")

    ### Determine hits, misses, false alarms, and true misses
    if leniency is None:
        tp   = np.where( (true >= 1) & (pred >= 1), 1, 0)        # True positives or hits
        fn = np.where( (true >= 1) & np.invert(pred >= 1), 1, 0) # False negatives or misses
        fp = np.where( np.invert(true >= 1) & (pred >= 1), 1, 0) # False positives or false alarms
        tn  = np.where( np.invert(true >= 1) & np.invert(pred >= 1), 1, 0) # True negatives or true misses
    else:
        tp = []; fn = []; fp = []; tn = []
        for t in range(true.shape[0]):
            # Determine the start and end of the liniency time scales
            start = 0 if t < leniency else t - leniency
            end   = true.shape[0] if (true.shape[0] - t) < leniency else t + leniency

            # Sum over the leniency period; note then that true_leniency >= 1 means the event happened in that period
            true_leniency = np.nansum(true[start:end,:,:], axis = 0)

            tp.append(np.where( (true_leniency >= 1) & (pred[t,:,:] >= 1), 1, 0))                   # True positives or hits
            fn.append(np.where( (true_leniency >= 1) & np.invert(pred[t,:,:] >= 1), 1, 0))          # False negatives or misses
            fp.append(np.where( np.invert(true_leniency >= 1) & (pred[t,:,:] >= 1), 1, 0))          # False positives or false alarms
            tn.append(np.where( np.invert(true_leniency >= 1) & np.invert(pred[t,:,:] >= 1), 1, 0)) # True negatives or true misses

        tp = np.stack(tp)
        fn = np.stack(fn)
        fp = np.stack(fp)
        tn = np.stack(tn)


    # Make sure NaNs are still applied and apply latitude weights here as part of determining contingency table
    tp = np.where(np.isnan(true) | np.isnan(pred), np.nan, tp) * latitude_weights
    fn = np.where(np.isnan(true) | np.isnan(pred), np.nan, fn) * latitude_weights
    fp = np.where(np.isnan(true) | np.isnan(pred), np.nan, fp) * latitude_weights
    tn = np.where(np.isnan(true) | np.isnan(pred), np.nan, tn) * latitude_weights

    # Calculate classification metrics (accuracy, recall, precision, FAR, POD, F1-score)
    hits_random = (tp + fn) * (tp + fp) / N
    accuracy  = (tp + tn) / (tp + tn + fp + fn)
    recall    = tp / (tp + fn)
    precision = tp / (tp + fp)
    far       = fp / (fp + tn)
    pod       = tp / (tp + fn)
    f1_score  = 2 * tp / (2 * tp + fp + fn)
    csi       = tp / (tp + fp + fn)
    ets       = (tp - hits_random) / (tp + fp + fn - hits_random)
    

    # Initialize the dictionary entries if necessary
    metrics_list = ['accuracy', 'recall', 'precision', 'far', 'f1_score', 'pod', 'csi', 'ets']
    for metric in metrics_list:
        if block_bootstrap:
            if '%s_%s_high'%(fd_label, metric) not in metrics_ts.keys():
                metrics_ts['%s_%s_high'%(fd_label, metric)] = []
            if '%s_%s_low'%(fd_label, metric) not in metrics_ts.keys():
                metrics_ts['%s_%s_low'%(fd_label, metric)] = []
        else:
            if '%s_%s'%(fd_label, metric) not in metrics_ts.keys():
                metrics_ts['%s_%s'%(fd_label, metric)] = []
            if '%s_%s'%(fd_label, metric) not in metrics_space.keys():
                metrics_space['%s_%s'%(fd_label, metric)] = np.zeros((forecast_length, I, J))

    # Make time series
    if block_bootstrap:
        # Note the averages will have shape (n_resample, T)
        ts = [
             np.nanmean(accuracy, axis = (-1, -2)),  # Accuracy
             np.nanmean(recall, axis = (-1, -2)),    # Recall
             np.nanmean(precision, axis = (-1, -2)), # Precision
             np.nanmean(far, axis = (-1, -2)),       # FAR
             np.nanmean(pod, axis = (-1, -2)),       # POD
             np.nanmean(f1_score, axis = (-1, -2)),  # F1-score
             np.nanmean(csi, axis = (-1, -2)),       # CSI
             np.nanmean(ets, axis = (-1, -2)),       # ETS
        ]

        for n, metric in enumerate(metrics_list):
            # Make the confidence intervals
            high, low = np.percentile(ts[n], [100 * (1 + alpha) / 2, 100 * (1 - alpha) / 2], axis = 0)

            # Append the confidence interval
            metrics_ts['%s_%s_high'%(fd_label, metric)].append(high)
            metrics_ts['%s_%s_low'%(fd_label, metric)].append(low)

    else:
        metrics_ts['%s_%s'%(fd_label, 'accuracy')].append(np.nanmean(accuracy, axis = (-1, -2)))
        metrics_ts['%s_%s'%(fd_label, 'recall')].append(np.nanmean(recall, axis = (-1, -2)))
        metrics_ts['%s_%s'%(fd_label, 'precision')].append(np.nanmean(precision, axis = (-1, -2)))
        metrics_ts['%s_%s'%(fd_label, 'far')].append(np.nanmean(far, axis = (-1, -2)))
        metrics_ts['%s_%s'%(fd_label, 'pod')].append(np.nanmean(pod, axis = (-1, -2)))
        metrics_ts['%s_%s'%(fd_label, 'f1_score')].append(np.nanmean(f1_score, axis = (-1, -2)))
        metrics_ts['%s_%s'%(fd_label, 'csi')].append(np.nanmean(csi, axis = (-1, -2)))
        metrics_ts['%s_%s'%(fd_label, 'ets')].append(np.nanmean(ets, axis = (-1, -2)))

        # Make spatial averages of metrics
        metrics_space['%s_%s'%(fd_label, 'accuracy')] += accuracy
        metrics_space['%s_%s'%(fd_label, 'recall')] += recall
        metrics_space['%s_%s'%(fd_label, 'precision')] += precision
        metrics_space['%s_%s'%(fd_label, 'far')] += far
        metrics_space['%s_%s'%(fd_label, 'pod')] += pod
        metrics_space['%s_%s'%(fd_label, 'f1_score')] += f1_score
        metrics_space['%s_%s'%(fd_label, 'csi')] += csi
        metrics_space['%s_%s'%(fd_label, 'ets')] += ets


def _make_classification_plots(
    metrics_ts, lead_times, 
    metrics_space, lat, lon, 
    fd_label, 
    subset, 
    metrics_list, 
    metrics_names, 
    full_names, 
    figure_path, 
    fd_type = 'standard'
    ):
    '''
    Make time-series and map plots of flash-drought classification metrics.

    Inputs:
    :param metrics_ts: Time-series classification metrics keyed by fd_label and metric name.
    :param lead_times: Lead times plotted on the time-series x-axis.
    :param metrics_space: Spatial classification metrics mapped for each lead time.
    :param lat: Latitudes of the spatial metrics.
    :param lon: Longitudes of the spatial metrics.
    :param fd_label: Flash-drought label used to look up metric keys and titles.
    :param subset: Region name added to titles and filenames. None uses the unsubset names.
    :param metrics_list: Metric names included in the plotted set.
    :param metrics_names: Display names paired with metrics_list.
    :param full_names: Map from fd_label to the figure title.
    :param figure_path: Directory the figures are saved in.
    :param fd_type: Which classification case to plot. standard and onset select different filenames.

    Outputs:
    :param result: None. The figures are saved.
    '''

    metrics = [
        metrics_ts['%s_accuracy'%fd_label],
        metrics_ts['%s_recall'%fd_label],
        metrics_ts['%s_precision'%fd_label],
        metrics_ts['%s_far'%fd_label],
        metrics_ts['%s_f1_score'%fd_label],
    ]

    title = full_names[fd_label] if subset is None else '%s for %s'%(full_names[fd_label], subset.title())
    if fd_type == 'standard':
        filename = 'fd_classification_ts_%s.png'%fd_label if subset is None else '%s_fd_classification_ts_%s.png'%(subset, fd_label)
        filename_csi = 'fd_classification_threat_scores_ts_%s.png'%fd_label if subset is None else '%s_fd_classification_threat_scores_ts_%s.png'%(subset, fd_label)
    elif fd_type == 'onset':
        filename = 'fd_onset_classification_ts_%s.png'%fd_label if subset is None else '%s_fd_onset_classification_ts_%s.png'%(subset, fd_label)
        filename_csi = 'fd_onset_classification_threat_scores_ts_%s.png'%fd_label if subset is None else '%s_fd_onset_classification_threat_scores_ts_%s.png'%(subset, fd_label)
    elif fd_type == 'termination':
        filename = 'fd_termination_classification_ts_%s.png'%fd_label if subset is None else '%s_fd_termination_classification_ts_%s.png'%(subset, fd_label)
        filename_csi = 'fd_termination_classification_threat_scores_ts_%s.png'%fd_label if subset is None else '%s_fd_termination_classification_threat_scores_ts_%s.png'%(subset, fd_label)

    # Make time series plot
    plot_classification_metrics(
        metrics, 
        lead_times,
        metrics_names[:5],
        title,
        colors = ['k', 'r', 'b', 'darkgreen', 'orange'],
        add_variation = False,
        path = figure_path, 
        savename = filename,
    )

    metrics = [
        metrics_ts['%s_csi'%fd_label],
        metrics_ts['%s_ets'%fd_label],
    ]

    # Make time series plot of CSI and ETS
    plot_classification_metrics(
        metrics, 
        lead_times,
        metrics_names[-2:],
        title,
        colors = ['r', 'b'],
        add_variation = False,
        path = figure_path, 
        savename = filename_csi,
    )

    # Make maps of FD classification maps
    for metric, metric_name in zip(metrics_list, metrics_names):
        # print(metric)
        if fd_type == 'standard':
            filename_1day  = 'africa_%s_classification_%s_1_day_forecast_map.png'%(fd_label, metric)
            filename_30day = 'africa_%s_classification_%s_30_day_forecast_map.png'%(fd_label, metric)
            filename_60day = 'africa_%s_classification_%s_60_day_forecast_map.png'%(fd_label, metric)
            filename_90day = 'africa_%s_classification_%s_90_day_forecast_map.png'%(fd_label, metric)
        elif fd_type == 'onset':
            filename_1day  = 'africa_%s_onset_classification_%s_1_day_forecast_map.png'%(fd_label, metric)
            filename_30day = 'africa_%s_onset_classification_%s_30_day_forecast_map.png'%(fd_label, metric)
            filename_60day = 'africa_%s_onset_classification_%s_60_day_forecast_map.png'%(fd_label, metric)
            filename_90day = 'africa_%s_onset_classification_%s_90_day_forecast_map.png'%(fd_label, metric)
        elif fd_type == 'termination':
            filename_1day  = 'africa_%s_termination_classification_%s_1_day_forecast_map.png'%(fd_label, metric)
            filename_30day = 'africa_%s_termination_classification_%s_30_day_forecast_map.png'%(fd_label, metric)
            filename_60day = 'africa_%s_termination_classification_%s_60_day_forecast_map.png'%(fd_label, metric)
            filename_90day = 'africa_%s_termination_classification_%s_90_day_forecast_map.png'%(fd_label, metric)

        # 1 day forecast map
        plot_map(
            metrics_space['%s_%s'%(fd_label, metric)][0,:,:], 
            lat, lon, 
            metric_name,
            title = '%s for %s'%(metric_name, full_names[fd_label]),
            cmin = 0,
            cmax = 1,
            path = figure_path, 
            savename = filename_1day,
        )

        # 30 day forecast map
        plot_map(
            metrics_space['%s_%s'%(fd_label, metric)][29,:,:], 
            lat, lon, 
            metric_name,
            title = '%s for %s'%(metric_name, full_names[fd_label]),
            cmin = 0,
            cmax = 1,
            path = figure_path, 
            savename = filename_30day,
        )

        # 60 day forecast map
        plot_map(
            metrics_space['%s_%s'%(fd_label, metric)][59,:,:], 
            lat, lon, 
            metric_name,
            title = '%s for %s'%(metric_name, full_names[fd_label]),
            cmin = 0,
            cmax = 1,
            path = figure_path, 
            savename = filename_60day,
        )

        # 90 day forecast map
        plot_map(
            metrics_space['%s_%s'%(fd_label, metric)][89,:,:], 
            lat, lon, 
            metric_name,
            title = '%s for %s'%(metric_name, full_names[fd_label]),
            cmin = 0,
            cmax = 1,
            path = figure_path, 
            savename = filename_90day,
        )


if __name__ == '__main__':
    # Create a parser to parse and process command line inputs
    description = 'Display forecast results from a CREDIT model'
    parser = ArgumentParser(description=description, fromfile_prefix_chars='@')
    parser.add_argument('--rotations', type = int, default = -1, help = 'Number of rotations to use in the analysis. -1 gets all rotations')
    parser.add_argument('--single_experiment_run', action = 'store_true', help = 'Makle results based on a single rotation/experiment with test years of 2020 and 2021')
    parser.add_argument('--additional_model', type = str, default = 'none', help = 'Evaluate a U-net or ViT (SWin) model if desired')
    parser.add_argument('-var', '--variable', type = str, default = 'soil moisture 1', help = 'Full variable name of the variable being plotted in the case study')
    parser.add_argument('--subset', type = str, default = 'none', help = 'Subset the data to a given region before calculating metrics')
    parser.add_argument('--apply_mask', action = 'store_true', help = 'Apply land-sea and aridity masks to certain variables')
    parser.add_argument('--block_bootstrap', action = 'store_true', help = 'Apply block bootstrapping along the time axis for metric calculations')
    parser.add_argument('--variable_index', type = int, default = 0, help = 'Index of variable to apply block bootstrap for when making subset metrics')
    parser.add_argument('--case_study_start_date', type = str, default = '2020-03-01', help = 'Start date of the case study to examine (must be in a format pd.to_datetime can read)')

    # Pathing arguments
    parser.add_argument('--prediction_path', type = str, default = '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results', help = 'Path to credit predictions, where the forecasts directory is')
    parser.add_argument('--data_path', type = str, default = '/ourdisk/hpc/ai2es/sedris/credit_datasets', help = 'Path to true labels and climatology dataset')
    parser.add_argument('--figure_path', type = str, default = '/ourdisk/hpc/ai2es/sedris/droughtformer_project/scripts/figures', help = 'path to where the created figures are stored')

    # SLURM and other multiprocessing arguments
    parser.add_argument('--nprocesses', type = int, default = 1, help = 'Number of multiprocesses to use when calculating metrics for subsets')
    parser.add_argument('--calculate_fd_indices', action = 'store_true', help = 'Calculate FD indices (SESR and FDII) with ET, PET, and SM predictions and replace old forecasts with them (may be time consuming)')
    parser.add_argument('--fd_task_number', type = int, default = -1, help = 'ID number indicating which files to loop through in FD index calculation. -1 = loop through all files')

    # Type of analyses to conduct arguments
    parser.add_argument('--make_clim_metrics', action = 'store_true', help = 'Make climatology and persistence metric calculations and save this results (note this is very time consuming)')
    parser.add_argument('--make_subset_metrics', action = 'store_true', help = 'Make metric calculations on a subset of the globe and save this results (note this is very time consuming)')
    parser.add_argument('--make_performance_plots', action = 'store_true', help = 'Make the performance plots (performance metrics vs forecast length)')
    parser.add_argument('--make_variation_plots', action = 'store_true', help = 'Make the plots comparing variation of data/data anomalies')
    parser.add_argument('--make_score_cards', action = 'store_true', help = 'Make the score cards')
    parser.add_argument('--make_case_studies', action = 'store_true', help = 'Make case study plots for multiple variables (metric distribution histograms, spatial distribution maps, model prediction maps and gifs)')
    parser.add_argument('--appendix_figure', action = 'store_true', help = "Make the figure comparing different up sampling experiments for the manuscript's appendix")
    parser.add_argument('--make_fd_metrics', action = 'store_true', help = 'Make classification metrics of FD predictions')
    parser.add_argument('--make_feature_importance_plots', action = 'store_true', help = 'Make plots of permutation importances and SHAP values')

    # Parse the arguments
    args = parser.parse_args()

    if args.single_experiment_run:
        # Test years in the single experiment run.
        years = np.array([2020, 2021])

        # Rotation for a single experiment
        if args.additional_model == 'unet':
            rotations = ['unet']
        elif args.additional_model == 'vit':
            rotations = ['swin']
        else:
            rotations = ['single_run']
    else:

        # Get all the rotations to use in the analysis
        if args.rotations == -1:
            rotations = np.arange(len(path_to_rotation) - 3)
        else:
            rotations = np.arange(args.rotations)

        # Determine all the years used in defined rotations
        years = []
        print(rotations)
        for rot in rotations:
            year_list = test_years[rot]
            [years.append(year) for year in year_list]

        years = np.sort(years)

    # Preset the forecast length
    forecast_length = 90

    # Determine if subset is a known subset; if not set to ignore it
    if args.subset.lower() not in subsets:
        args.subset = None

    # Get the short name of the variable
    sname = short_names[args.variable.lower()]

    # Make all datetimes in the selected rotations
    rotation_dates = []
    for year in years:
        # Start date in the year
        start_tmp = datetime(year, 1, 1)
        end_tmp = datetime(year, 4, 4) if year == 2024 else datetime(year, 12, 31) # Special case for last year in the dataset
        N_days = (end_tmp - start_tmp).days+1
        
        # Construct the array of datetimes for given year
        dates_tmp = np.array([start_tmp + timedelta(days = day) for day in range(N_days)])
        rotation_dates.append(dates_tmp)

    
    # Concatenate all years into a single array for all dates in the rotations
    rotation_dates = np.concatenate(rotation_dates)
    # print(rotation_dates)

    # Collect all months in the used rotations
    months = np.array([date.month for date in rotation_dates])

    # Get all the datetimes available in the full dataset will be done for
    start_date = datetime(2001, 1, 1); end_date = datetime(2024, 12, 31) - timedelta(days = forecast_length+1)
    N_days = (end_date - start_date).days+1
    
    # Construct the array of datetimes
    all_dates = np.array([start_date + timedelta(days = day) for day in range(N_days)])

    # Make FD indices if requested
    if args.calculate_fd_indices:
        make_fd_indices(args, rotations)

    # Make climatology and persistence metrics if requested
    if args.make_clim_metrics:
        
        print('Calculating performance metrics for climatology and persistence')
        if args.nprocesses > 1:
            # Use multiprocessing to make climatology and persistence metrics for multiple timestamps at a time

            # Set the argument parameters
            param_args = [(args, timestamp) for timestamp in all_dates[:-1]]

            # Make the climatology and persistence metrics via multiprocessing
            with mp.Pool(args.nprocesses) as pool:
                data = pool.starmap(make_climatology_and_persistence_metrics, param_args)
        else:
            # Make the climatology and persistence metrics one timestamp at a time
            for timestamp in tqdm(all_dates):
                make_climatology_and_persistence_metrics(args, timestamp)

    # Make performance metrics over a specific region if requested
    if args.make_subset_metrics:
        # Make sure there is a designated subset to run this
        if args.subset is None:
            assert "--make_subset_metrics cannot be run when --subset is None"

        print('Calculating performance metrics for a subset region')
        if args.block_bootstrap:
            calculate_metric_bootstrap(args)
        else:
            if args.nprocesses > 1:
                # Make the subset metrics for multiple timestamps simultaneously via multiprocessing

                # Set the function parameters
                param_args = [(args, timestamp) for timestamp in rotation_dates]

                # Use multiprocessing to make multiple subset metrics
                with mp.Pool(args.nprocesses) as pool:
                        data = pool.starmap(make_subset_metrics, param_args)
            else:
                # Make the subset metrics one timestamp at a time
                for timestamp in tqdm(rotation_dates):
                    make_subset_metrics(args, timestamp)


    # Initial list of metrics metrics; load in a test set of metrics that is known to exist
    # metrics_initial = pd.read_csv('%s/forecasts/metrics/%04d-01-01T00Z.csv'%(path_to_rotation[0], test_years[0][0]), sep = ',',
    #                               header = 0, index_col = 0, nrows = forecast_length) # Read 90 rows for all forecasts
    rotation_path = path_to_rotation[rotations[0]]
    metrics_initial = pd.read_csv('%s/forecasts/metrics/%04d-01-01T00Z.csv'%(rotation_path, years[0]), sep = ',',
                                                                             header = 0, index_col = 0, nrows = forecast_length) # Read 90 rows for all forecasts 
    
    fh = metrics_initial['forecast_step'] # Collect the forecast hours/days (used as x axis in some plots)

    # Load performance calculations in time and forecast day if any of the plots using them will be made
    if args.make_performance_plots | args.make_score_cards:
        if args.block_bootstrap:
            from functools import reduce
            # Gather and merge all files into one

            for timestamp in rotation_dates:
                # Filename of the merged dataset
                filename = '%04d-%02d-%02dT00Z_%s_block_bootstrap.csv'%(timestamp.year, timestamp.month, timestamp.day, args.subset)

                if np.invert(os.path.exists('%s/forecasts/metrics/%s'%(rotation_path, filename))):  
                    date = timestamp + timedelta(days = 1)
                    filenames = '%04d-%02d-%02dT00Z_*_%s_block_bootstrap.csv'%(date.year, date.month, date.day, args.subset)
                    dfs = []
                    files = glob("%s/cache/%s/%s"%(rotation_path, args.subset, filenames), recursive = True)
                    # print("%s/cache/%s/%s"%(rotation_path, args.subset, filenames))
                    for file in np.sort(files): # Sort the files so they are all in the same order regardless of timestamp
                        dfs.append(
                            pd.read_csv(file, sep = ',',
                                        # names = metrics_initial.columns, 
                                        index_col = 0, 
                                        header = 0,
                                        nrows = forecast_length)
                        )
                    
                    # Merge the dataframes into one
                    df = reduce(lambda x, y: pd.merge(x, y, right_index = True, left_index = True), dfs)

                    # Check the full dataframe
                    # print(df)

                    # Now write the data frame a normal file load_metrics typically reads
                    df.to_csv('%s/forecasts/metrics/%s'%(rotation_path, filename), index = True, mode = 'w')

        metric_list, clim_list, persist_list = load_metrics(
            rotations, 
            all_dates, 
            test_years, 
            subset = args.subset, 
            forecast_length = forecast_length, 
            block_bootstrap = args.block_bootstrap,
            path_to_data = args.prediction_path, 
            paths_to_rotation = path_to_rotation,
        )


    # Make performance plots if requested
    if args.make_performance_plots:
        # Check if one of the FD indices was determined to metric list, and if so, add FD indices to the initial columns
        keys = []
        for key in metric_list.keys():
            keys.append(key)

        # Note add_fd_indices adds all indices at once, so only the existence of one needs to be checked
        if ("acc_sesr" in keys) & ("mae_sesr" in keys) & ("mse_sesr" in keys) & ("rmse_sesr" in keys): # Ensure all metrics were determined for FD indices
            metrics_initial["acc_sesr"] = None; metrics_initial["mae_sesr"] = None; metrics_initial["mse_sesr"] = None; metrics_initial["rmse_sesr"] = None 
            metrics_initial["acc_fdii1"] = None; metrics_initial["mae_fdii1"] = None; metrics_initial["mse_fdii1"] = None; metrics_initial["rmse_fdii1"] = None
            metrics_initial["acc_fdii2"] = None; metrics_initial["mae_fdii2"] = None; metrics_initial["mse_fdii2"] = None; metrics_initial["rmse_fdii2"] = None
            metrics_initial["acc_fdii3"] = None; metrics_initial["mae_fdii3"] = None; metrics_initial["mse_fdii3"] = None; metrics_initial["rmse_fdii3"] = None
            metrics_initial["acc_fdii4"] = None; metrics_initial["mae_fdii4"] = None; metrics_initial["mse_fdii4"] = None; metrics_initial["rmse_fdii4"] = None 
            

        # Load a U-net and ViT model for comparison
        metric_unet, _, _ = load_metrics(
            ['unet'], 
            all_dates, 
            test_years, 
            subset = args.subset, 
            forecast_length = forecast_length, 
            block_bootstrap = False, # args.block_bootstrap,
            path_to_data = args.prediction_path, 
            paths_to_rotation = path_to_rotation,
        )

        metric_vit, _, _ = load_metrics(
            ['swin'], 
            all_dates, 
            test_years, 
            subset = args.subset, 
            forecast_length = forecast_length, 
            block_bootstrap = False, # args.block_bootstrap,
            path_to_data = args.prediction_path, 
            paths_to_rotation = path_to_rotation,
        )

        # Make the plots for each variable and performance metric
        for metric in metrics_initial.columns:
            if metric in skip_variables: # These include time and forecast_step, which is what the metrics are plotted against
                continue
            
            # Parse the metric information into its individual parts
            metric_name, var_name, level = get_metric_information(metric)

            # Clarify plotting name if multiple upper air variables are used
            if level == 0:
                plot_sname = '200 mb ' + var_name
            elif level == 1:
                plot_sname = '500 mb ' + var_name
            else:
                plot_sname = var_name

            if (var_name == 'Overall'):# & (args.subset is not None):
                continue

            # Average over all predictions
            # metric_plot = np.nanmean(metric_list[metric], axis = 0)
            # clim_plot = np.nanmean(clim_list[metric], axis = 0)
            # persist_plot = np.nanmean(persist_list[metric], axis = 0)
            
            if (metric_name == 'rmse') | (metric_name == 'acc'):
                # Perform statistical significance test here between metric_list[metric] and clim_list[metric]
                # Recall that metric_list[metric].shape = time x forecast_day
                # Potential DM test:
                # Based heavily on the code by johntwk on: https://github.com/johntwk/Diebold-Mariano-Test/blob/master/dm_test.py
                d = clim_list[metric]**2 - metric_list[metric]**2 # Compares MSE
                def calculate_dm(d):
                    # Get the mean the mean error difference
                    d_bar = np.nanmean(d)

                    # Typiecally taken that h = N^(1/3) + 1
                    h = np.round(d.shape[0]**(1/3) + 1)
                    h = int(h)

                    # Determine auto covariance
                    def autocovariance(xi, N, k, x_mean):
                        conv = 0

                        # Summation to get the auto covariance
                        for i in range(N-k):
                            conv = conv + ((xi[i+k] + x_mean) * (xi[i] - x_mean))

                        return conv/N
                    
                    # Determine the gamm value for all h
                    gamma = []
                    for lag in range(h):
                        gamma.append(autocovariance(d, d.shape[0], lag, d_bar))
                    
                    # Get V_d
                    v_d = (gamma[0] + 2*np.nansum(gamma[1:]))/d.shape[0]

                    # Determine the harvey adjustment
                    harvey_adjustment = np.sqrt((d.shape[0] + 1 - 2*h + h*(h-1)/d.shape[0])/d.shape[0])

                    # Now calculate the Diebold-Mariano statistic
                    dm_statistic = harvey_adjustment*d_bar/np.sqrt(v_d)
                    
                    # Determine the p-value of the DM statistic by comparing to the t distribution
                    p_value = 2 * stats.t.cdf(-1*np.abs(dm_statistic), df = d.shape[0] - 1)

                    return dm_statistic, p_value
                
                # Calculate the DM statistic and p-value for each forecast step
                dm_statistic = []; p_value = []
                for j in range(d.shape[1]):
                   dm, pv = calculate_dm(d[:,j])
                   dm_statistic.append(dm); p_value.append(pv)

                # Write results to a csv file
                forecast_hour = np.arange(d.shape[1])+1
                # Get the average RMSE values
                metric_mean = np.nanmean(metric_list[metric], axis = 0)
                clim_mean = np.nanmean(clim_list[metric], axis = 0)

                # Begin writing the csv
                with open('%s_%s_%s_statistical_significance.csv'%(metric_name, var_name, args.subset), 'w') as file:
                  # Write the header
                  file.write('forecast_day,rmse,rmse_clim,dm_statistic,p_value\n')

                  # Write the statistical comparison data
                  for j in range(d.shape[1]):
                      file.write('%d,%4.2f,%4.2f,%4.2f,%6.4f\n'%(forecast_hour[j], metric_mean[j], clim_mean[j], dm_statistic[1], p_value[j]))

            # First plot is over all months
            metric_plot = metric_list[metric]
            clim_plot = clim_list[metric]
            persist_plot = persist_list[metric]
            if ("sesr" in var_name) | ("fdii" in var_name):
                add_plots = None # Note FD indices have not been determined for U-net or SWin transformers
            else:
                u_net_plot = metric_unet[metric]
                vit_plot = metric_vit[metric]
                add_plots = (np.nanmean(u_net_plot, axis = 0), np.nanmean(vit_plot, axis = 0))

            if args.block_bootstrap:
                metric_plot_high = np.nanmean(metric_list[f"{metric}_high"], axis = 0)
                metric_plot_low = np.nanmean(metric_list[f"{metric}_low"], axis = 0)
                # print(metric)
                # print(metric_plot_high)
                # print(metric_plot_low)

            # Make the first set of performance plots
            savename = '%s_in_forecast_hour.png'%metric if args.subset is None else '%s_%s_in_forecast_hour.png'%(args.subset, metric)
            plot_metric(
                metric_plot, 
                fh, 
                metric_name, 
                plot_sname, 
                climatology = clim_plot, 
                persistence = persist_plot,
                month = None, year = None, 
                add_variation = True,
                variation = (metric_plot_low, metric_plot_high) if args.block_bootstrap else None,
                additional_plots = add_plots,
                additional_plot_labels = ("U-Net", "SWin"),
                additional_plot_colors = ("darkgreen", "darkmagenta"),
                path = args.figure_path, 
                savename = savename,
            )
            
            # Average over all NH spring and summer predictions
            ind = np.where( (months >= 3) & (months <= 8) )[0]

            # metric_plot = np.nanmean(metric_list[metric][ind,:], axis = 0)
            # clim_plot = np.nanmean(clim_list[metric][ind,:], axis = 0)
            # persist_plot = np.nanmean(persist_list[metric][ind,:], axis = 0)
            metric_plot = metric_list[metric][ind,:]
            clim_plot = clim_list[metric][ind,:]
            persist_plot = persist_list[metric][ind,:]
            if ("sesr" in var_name) | ("fdii" in var_name):
                add_plots = None # Note FD indices have not been determined for U-net or SWin transformers
            else:
                u_net_plot = metric_unet[metric][ind,:]
                vit_plot = metric_vit[metric][ind,:]
                add_plots = (np.nanmean(u_net_plot, axis = 0), np.nanmean(vit_plot, axis = 0))

            if args.block_bootstrap:
                metric_plot_high = np.nanmean(metric_list[f"{metric}_high"][ind,:], axis = 0)
                metric_plot_low = np.nanmean(metric_list[f"{metric}_low"][ind,:], axis = 0)

            # Make the second set of performance plots for summer months
            savename = '%s_summer_in_forecast_hour.png'%metric if args.subset is None else '%s_%s_summer_in_forecast_hour.png'%(args.subset, metric)
            plot_metric(
                metric_plot, 
                fh, 
                metric_name, 
                plot_sname, 
                climatology = clim_plot, 
                persistence = persist_plot,
                month = 6, year = None, 
                add_variation = True,
                variation = (metric_plot_low, metric_plot_high) if args.block_bootstrap else None,
                additional_plots = add_plots,
                additional_plot_labels = ("U-Net", "SWin"),
                additional_plot_colors = ("darkgreen", "darkmagenta"),
                path = args.figure_path, 
                savename = savename,
            )

            # Average over all NH fall and winter predictions
            ind = np.where( (months >= 9) | (months <= 2) )[0]

            # metric_plot = np.nanmean(metric_list[metric][ind,:], axis = 0)
            # clim_plot = np.nanmean(clim_list[metric][ind,:], axis = 0)
            # persist_plot = np.nanmean(persist_list[metric][ind,:], axis = 0)
            metric_plot = metric_list[metric][ind,:]
            clim_plot = clim_list[metric][ind,:]
            persist_plot = persist_list[metric][ind,:]
            if ("sesr" in var_name) | ("fdii" in var_name):
                add_plots = None # Note FD indices have not been determined for U-net or SWin transformers
            else:
                u_net_plot = metric_unet[metric][ind,:]
                vit_plot = metric_vit[metric][ind,:]
                add_plots = (np.nanmean(u_net_plot, axis = 0), np.nanmean(vit_plot, axis = 0))

            if args.block_bootstrap:
                metric_plot_high = np.nanmean(metric_list[f"{metric}_high"][ind,:], axis = 0)
                metric_plot_low = np.nanmean(metric_list[f"{metric}_low"][ind,:], axis = 0)

            # Make the final set of performance plots for winter months
            savename = '%s_winter_in_forecast_hour.png'%metric if args.subset is None else '%s_%s_winter_in_forecast_hour.png'%(args.subset, metric)
            plot_metric(
                metric_plot, 
                fh, 
                metric_name, 
                plot_sname, 
                climatology = clim_plot, 
                persistence = persist_plot,
                month = 12, year = None, 
                add_variation = True,
                variation = (metric_plot_low, metric_plot_high) if args.block_bootstrap else None,
                additional_plots = add_plots,
                additional_plot_labels = ("U-Net", "SWin"),
                additional_plot_colors = ("darkgreen", "darkmagenta"),
                path = args.figure_path, 
                savename = savename,
            )
            
    # Score card calculations
    if args.make_score_cards:
        # List of metrics and variables to make score cards of
        metrics_to_plot = ['rmse', 'mae', 'acc']
        variables_to_plot = ['tp', 'tp_30d', 'e', 'pev', 'ndvi', 'evi', 'lai', 'fpar', 'd2m', 'tair', 'sp',
                             'swvl1', 'swvl2', 'swvl3', 'swvl4']#, 'fdii1', 'fdii2', 'fdii3', 'fdii4', 'sesr']

        # Determine some colorbar information based on the metric
        for metric in metrics_to_plot:
            if metric == 'acc':
                cmin = -10; cmax = 10; cint = 1
            else:
                cmin = -15; cmax = 15; cint = 1

            # Make the score cards for each of the each metric and variable
            for variable in variables_to_plot:
                if args.block_bootstrap:
                    # Determine confidence interval if block bootstrapping was performed
                    conf_interval = (metric_list['%s_%s_low'%(metric, variable)], metric_list['%s_%s_high'%(metric, variable)])
                else:
                    conf_interval = None

                savename = 'score_card_%s_%s.png'%(metric, variable) if args.subset is None else 'score_card_%s_%s_%s.png'%(metric, variable, args.subset)
                make_score_cards(clim_list['%s_%s'%(metric, variable)], metric_list['%s_%s'%(metric, variable)],
                                 months, variable = variable, score = metric, 
                                 subset = args.subset,
                                 conf_interval = conf_interval,
                                 cmin = cmin, cmax = cmax, cint = cint, 
                                 path = args.figure_path, savename = savename)

    # Make the plots evaluating model variation if requested
    if args.make_variation_plots:
        make_variation_plots(args)
       
    # Build separate section for block bootsrapping, and load in all at once, perform classification, then metrics with block bootstrapping...

    # Make categorical metric plots of identified FD predictions
    if args.make_fd_metrics:
        # Note args.apply_mask is never used here because masks should already have been applied during the FD calculation step
        lat = None; lon = None

        # For increased generality, determine the rotation from the timestamp
        if args.single_experiment_run:
            rot = 'single_run'
        else:
            for key in test_years.keys():
                if timestamp.year in test_years[key]:
                    rot = key

            if rot in ["single_run", "swin", "unet"]:
                # Note all three have the same test years, 
                # so the above loop takes the last one it iterates over (unet)
                # So select out the correct one of the three
                if args.additional_model == "unet":
                    rot = "unet"
                elif args.additional_model == "vit":
                    rot = "swin"
                else:
                    rot = "single_run" 

        # Obtain the path to the performance metric data
        path = path_to_rotation[rot]

        # FD labels
        fd_labels = ['sesr_fd', 'sm_fd1', 'sm_fd2', 'sm_fd3', 'sm_fd4', 'fdii1', 'fdii2', 'fdii3', 'fdii4']
        # fd_labels = ['sm_fd2', ]

        # Collect all the file names for the predictions
        # date_str = timestamp.strftime('%Y-%m-%dT%HZ')
        directories = glob('%s/forecasts/*'%path, recursive = True)

        # Initialize the true label
        true = {}
        for fd_label in fd_labels:
            true[fd_label] = []

        # Load true FD labels
        print('Loading true labels')
        years = []

        # Collect all unique years in the forecast windows
        years = test_years[rot]
        years.append(years[-1] + 1)

        dates_true = []
        for year in years:
            # Load the diagnostic dataset that has the time labels
            root = zarr.open('%s/diagnostic.%04d.zarr'%(args.data_path, year), mode = 'r')

            times_true = root['time'][:]
            times_true = pd.to_datetime(times_true).to_numpy(dtype = datetime)
            dates_true.append(times_true)

            lat = root['latitude'][:]
            lon = root['longitude'][:]

            root = zarr.open('%s/categorical.%04d.zarr'%(args.data_path, year), mode = 'r')
            for fd_label in fd_labels:
                true[fd_label].append(root[fd_label][:])

        # Load the latitude weights
        latitude_weights, latitude, longitude = load_lat_weights(
            filename = "lat_and_lons.nc",
            path = args.data_path,
            subset = args.subset,
        )

        # Concatenate the true labels into full arrays and subset if necessary
        dates_true = np.concatenate(dates_true)
        for fd_label in fd_labels:
            true[fd_label] = np.concatenate(true[fd_label])

            # Reduce to subset region
            if args.subset is not None:
                true[fd_label], lat_sub, lon_sub = subset_data(true[fd_label], lat[:,0], lon[0,:], args.subset)
            else:
                lat_sub = lat; lon_sub = lon

        # print(true['sesr_fd'].shape)
        print(true['sm_fd2'].shape)
        print(dates_true.shape)

        # Reverse latitude so plotting is the correct orientation
        lat_sub = lat_sub[::-1]

        # Load and process FD predictions
        print('Loading prediction data and making classification metrics')
        metrics_ts = {}
        metrics_space = {}
        metrics_onset_ts = {}
        metrics_onset_space = {}
        metrics_term_ts = {}
        metrics_term_space = {}

        N = len(directories)
        if args.block_bootstrap:
            # data = {}
            
            # Load full dataset
            print("Loading forecasts")
            for label in fd_labels:
                if np.invert(os.path.exists(f"{path}/{label}_forecasts_{args.subset}.nc")):
                    raise Exception(f"full forecast dataset must be created as and stored as {path}/{label}_forecasts_{args.subset}.nc to block bootstrap.")
                else:
                    with Dataset(f"{path}/{label}_forecasts_{args.subset}.nc", "r") as nc:
                        data = nc.variables[label][:]
                        pred_times_str = nc.variables["forecast_times"][:]

                        T, forecast_length, I, J = data.shape
                        pred_times = np.empty((T, forecast_length), dtype = datetime)
                        for t in range(T):
                            for fh in range(forecast_length):
                                pred_times[t,fh] = datetime.fromisoformat(str(pred_times_str[t,fh]))

                # Block bootstrap resampling indices
                bootstrap_indices, _ = block_bootstrap_time_indices(
                    data.shape[0],
                    n_resamples = 1000, 
                    block_length = forecast_length, # block length equal to forecast length
                    method = "circular",
                    time_axis = 0,
                )

                # Determine where FD onset and termination occurs
                true_onset = np.where( (true[label][:-1,:,:] == 0) & (true[label][1:,:,:] >= 1), 1, 0)
                true_term  = np.where( (true[label][:-1,:,:] >= 1) & (true[label][1:,:,:] == 0), 1, 0)
                pred_onset = np.where( (data[:,:-1,:,:] == 0) & (data[:,1:,:,:] >= 1), 1, 0)
                pred_term  = np.where( (data[:,:-1,:,:] >= 1) & (data[:,1:,:,:] == 0), 1, 0)
                # Append 0s to the end to make them have forecast_length = 90
                pred_onset = np.concatenate([pred_onset, np.zeros((T, 1, I, J))], axis = 1)
                pred_term = np.concatenate([pred_term, np.zeros((T, 1, I, J))], axis = 1)

                # To minimize RAM usage, perform tasks 1 forecast at a time
                for t in tqdm(range(T), desc = "Calculating metrics"):
                    # Determine overlapping dates
                    ind = np.where( (dates_true >= pred_times[t,0]) & (dates_true <= pred_times[t,-1]) )[0]

                    # true_onset = np.zeros((forecast_length, I, J))
                    # true_term  = np.zeros((forecast_length, I, J))
                    # pred_onset = np.zeros((forecast_length, I, J))
                    # pred_term  = np.zeros((forecast_length, I, J))

                    # true_labels = true[label][ind,:,:]
    
                    # for t_pred in range(data[fd_label].shape[1]-1):
                    #     true_onset[t_pred,:,:] = np.where( (true_labels[t_pred,:,:] == 0) & (true_labels[t_pred+1,:,:] >= 1), 1, 0)
                    #     true_term[t_pred,:,:]  = np.where( (true_labels[t_pred,:,:] >= 1) & (true_labels[t_pred+1,:,:] == 0), 1, 0)
                    #     pred_onset[t_pred,:,:] = np.where( (data[label][t,t_pred,:,:] == 0) & (data[label][t,t_pred+1,:,:] >= 1), 1, 0)
                    #     pred_term[t_pred,:,:]  = np.where( (data[label][t,t_pred,:,:] >= 1) & (data[label][t,t_pred+1,:,:] == 0), 1, 0)

                    # Collect the measured metrics
                    ### Determine hits, misses, false alarms, and true misses
                    _determine_classification_metrics(true[label][ind,:,:], data[t,:,:,:], metrics_ts, metrics_space, label, latitude_weights = latitude_weights)
    
                    ### Determine metrics for FD onset
                    _determine_classification_metrics(true_onset[ind,:,:], pred_onset[t,:,:,:], metrics_onset_ts, metrics_onset_space, label, leniency = 5, latitude_weights = latitude_weights)
    
                    ### Determine metrics for FD termination
                    _determine_classification_metrics(true_term[ind,:,:], pred_term[t,:,:,:], metrics_term_ts, metrics_term_space, label, leniency = 5, latitude_weights = latitude_weights)

                    ##### Use resamples to collect the measured metrics confidence intervals

                    resample_ind = bootstrap_indices[:,t]
                    resample_ind = resample_ind[:,np.newaxis]
                    resample_ind_pred = resample_ind.copy()
                    resample_ind_pred[1] = t
                    resample_ind = resample_ind[:, None] + np.arange(forecast_length)[None, :]

                    ### Determine hits, misses, false alarms, and true misses
                    _determine_classification_metrics(
                        true[label][resample_ind,:,:].squeeze(), 
                        data[resample_ind_pred,:,:,:].squeeze(), 
                        metrics_ts, metrics_space, label, latitude_weights = latitude_weights, block_bootstrap = True, alpha = 0.95)
    
                    ### Determine metrics for FD onset
                    _determine_classification_metrics(
                        true_onset[resample_ind,:,:].squeeze(), 
                        pred_onset[resample_ind_pred,:,:,:].squeeze(), 
                        metrics_onset_ts, metrics_onset_space, label, leniency = 5, latitude_weights = latitude_weights, block_bootstrap = True, alpha = 0.95)
    
                    ### Determine metrics for FD termination
                    _determine_classification_metrics(
                        true_term[resample_ind,:,:].squeeze(), 
                        pred_term[resample_ind_pred,:,:,:].squeeze(), 
                        metrics_term_ts, metrics_term_space, label, leniency = 5, latitude_weights = latitude_weights, block_bootstrap = True, alpha = 0.95)

        else:
            for directory in new_sort(directories)[:-5]: # Exclude the last few entries outside the forecast period
                print(directory)
                files = glob('%s/pred_*.nc'%(directory), recursive = True)
                files_sorted = new_sort(files)

                # Load FD labels
                data = {}
                dates_pred = []
                for file in files_sorted:
                    with Dataset(file, 'r') as nc:
                        # Get the time label
                        time_pred = nc.variables['time'][:]
                        time_pred = datetime(1900,1,1) + timedelta(hours = time_pred.item())
                        dates_pred.append(time_pred)

                        # Get the lat and lon if they are not already loaded
                        if lat is None:
                            lat = nc.variables['latitude'][:]
                        if lon is None:
                            lon = nc.variables['longitude'][:]

                        for fd_label in fd_labels:
                            if fd_label not in data.keys():
                                data[fd_label] = []

                            data[fd_label].append(nc.variables[fd_label][:].squeeze().astype(np.float32))
                        
                dates_pred = np.array(dates_pred)
                for fd_label in fd_labels:
                    # Dataset now has a shape forecast_length x lat x lon
                    data[fd_label] = np.stack(data[fd_label])

                    # Reduce to subset region
                    if args.subset is not None:
                        data[fd_label], lat_sub, lon_sub = subset_data(data[fd_label], lat[:,0], lon[0,:], args.subset)
                    else:
                        lat_sub = lat; lon_sub = lon
                        lat_sub = lat_sub[::-1,:]

                    tmp = np.where(data[fd_label] == 0, np.nan, data[fd_label])
                    forecast_length, I, J = data[fd_label].shape
                    print(fd_label, np.nansum(tmp))

                    # data[fd_label].append(data_tmp[fd_label])

                ### Make classifications

                # Determine overlapping dates
                ind = np.where( (dates_true >= dates_pred[0]) & (dates_true <= dates_pred[-1]) )[0]

                for fd_label in fd_labels:
                    true_labels = true[fd_label][ind,:,:]
                    pred = data[fd_label]

                    # Determine where FD onset and termination occurs
                    true_onset = np.zeros((forecast_length, I, J))
                    true_term  = np.zeros((forecast_length, I, J))
                    pred_onset = np.zeros((forecast_length, I, J))
                    pred_term  = np.zeros((forecast_length, I, J))
                    for t in range(pred.shape[0]-1):
                        true_onset[t,:,:] = np.where( (true_labels[t,:,:] == 0) & (true_labels[t+1,:,:] >= 1), 1, 0)
                        true_term[t,:,:]  = np.where( (true_labels[t,:,:] >= 1) & (true_labels[t+1,:,:] == 0), 1, 0)
                        pred_onset[t,:,:] = np.where( (pred[t,:,:] == 0) & (pred[t+1,:,:] >= 1), 1, 0)
                        pred_term[t,:,:]  = np.where( (pred[t,:,:] >= 1) & (pred[t+1,:,:] == 0), 1, 0)

                    ### Determine hits, misses, false alarms, and true misses
                    _determine_classification_metrics(true_labels, pred, metrics_ts, metrics_space, fd_label, latitude_weights = latitude_weights)

                    ### Determine metrics for FD onset
                    _determine_classification_metrics(true_onset, pred_onset, metrics_onset_ts, metrics_onset_space, fd_label, leniency = 5, latitude_weights = latitude_weights)

                    ### Determine metrics for FD termination
                    _determine_classification_metrics(true_term, pred_term, metrics_term_ts, metrics_term_space, fd_label, leniency = 5, latitude_weights = latitude_weights)
        
        # Concatenate the time series and finish averaging the metrics in space
        for key in metrics_ts.keys():
            metrics_ts[key] = np.stack(metrics_ts[key])
            metrics_onset_ts[key] = np.stack(metrics_onset_ts[key])
            metrics_term_ts[key] = np.stack(metrics_term_ts[key])

            metrics_space[key] = metrics_space[key] / N
            metrics_onset_space[key] = metrics_onset_space[key] / N
            metrics_term_space[key] = metrics_term_space[key] / N

            print(metrics_ts[key].shape, metrics_space[key].shape)

        lead_times = np.arange(forecast_length) + 1
        metrics_list = ['accuracy', 'recall', 'precision', 'far', 'f1_score', 'pod', 'csi', 'ets']
        metrics_names = ['Accuracy', 'Recall/POD', 'Precision', 'FAR', 'F1-Score', 'Recall/POD', 'CSI', 'ETS']
        full_names = {
            'sesr_fd': 'SESR based FD', 
            'sm_fd1': '0 - 10 cm SM based FD', 
            'sm_fd2': '10 - 40 cm SM based FD', 
            'sm_fd3': '40 - 100 cm SM based FD', 
            'sm_fd4': '100 - 200 cm SM based FD', 
            'fdii1': '0 - 10 cm FDII based FD', 
            'fdii2': '10 - 40 cm FDII based FD', 
            'fdii3': '40 - 100 cm FDII based FD', 
            'fdii4': '100 - 200 cm FDII based FD',
        }

        for fd_label in fd_labels:
            # Make classification plots
            _make_classification_plots(
                metrics_ts, lead_times, 
                metrics_space, lat_sub, lon_sub, 
                fd_label, 
                args.subset, 
                metrics_list, 
                metrics_names, 
                full_names, 
                args.figure_path, 
                fd_type = 'standard'
            )
            

            # Make classification plots for FD onset
            _make_classification_plots(
                metrics_onset_ts, lead_times, 
                metrics_onset_space, lat_sub, lon_sub, 
                fd_label, 
                args.subset, 
                metrics_list, 
                metrics_names, 
                full_names, 
                args.figure_path, 
                fd_type = 'onset'
            )

            # Make classification plots for FD termination
            _make_classification_plots(
                metrics_term_ts, lead_times, 
                metrics_term_space, lat_sub, lon_sub, 
                fd_label, 
                args.subset, 
                metrics_list, 
                metrics_names, 
                full_names, 
                args.figure_path, 
                fd_type = 'termination'
            )
      
            
    # Make figures for feature importances
    if args.make_feature_importance_plots:
        import pandas as pds
        import shap
        import matplotlib.pyplot as plt
        from config import INPUT_VARIABLE_SYMBOLIC_NAMES  as input_names_long
        from config import OUTPUT_VARIABLE_NAMES as output_names
        from config import OUTPUT_VARIABLE_SYMBOLIC_NAMES as output_names_long

        # For increased generality, determine the rotation from the timestamp
        if args.single_experiment_run:
            rot = 'single_run'
        else:
            for key in test_years.keys():
                if timestamp.year in test_years[key]:
                    rot = key

            if rot in ["single_run", "swin", "unet"]:
                # Note all three have the same test years, 
                # so the above loop takes the last one it iterates over (unet)
                # So select out the correct one of the three
                if args.additional_model == "unet":
                    rot = "unet"
                elif args.additional_model == "vit":
                    rot = "swin"
                else:
                    rot = "single_run" 

        # Obtain the path to the performance metric data
        path = path_to_rotation[rot]

        # Collect all permutation importance files
        region = 'none' if args.subset is None else args.subset
        files = glob('%s/feature_importances/permutation/feature_importances_%s_*.csv'%(path, region), recursive = True)

        for file in np.sort(files):
            print(file)

            # Load feature importances for all instances
            data_df = pds.read_csv(file, sep = ',', index_col = 0)
            data_df = data_df.reset_index(names = 'input_names')
            data_df['input_names_long'] = input_names_long

            # Sort for the highest importances
            data_df = data_df.sort_values('importance', ascending = False)

            print(data_df)

            # Determine the output variable indices from the filename
            filename = file.split('/')[-1]
            output_indices = filename.split('_')
            output_indices = output_indices[3:] # [0] = feature, [1] = importances, [2] is region
            output_indices[-1] = output_indices[-1][:-4] # Strips .csv off the last entry
            print(output_indices)
            outputs = [output_names[int(ind)] for ind in output_indices]
            outputs_long = [output_names_long[int(ind)] for ind in output_indices]
            print(outputs)

            # Construct title and figure name
            title = ' Permutation Importances for Globe'  if args.subset is None else ' Permutation Importances for %s'%region.title()
            title = ', '.join(outputs_long) + title if len(outputs_long) < 5 else title[1:] # Strips out the white space at the start
            
            savename = 'feature_importances_barplot_global_' if args.subset is None else 'feature_importances_barplot_%s_'%region
            savename = savename + '_'.join(outputs) + '.png'
            print(title, savename)

            # Make bar plots of mean importances with with standard deviation error bars; top 10 variables
            make_barplot(
                data_df['importance'][:10], 
                data_df['input_names_long'][:10], 
                bars_std = data_df['importance_std'][:10], # Note the index is the input variable names 
                title = title, 
                ylabel = 'Permutation Importances', 
                path = args.figure_path, 
                savename = savename,
            )

        # Load feature importance SHAP values
        files = glob('%s/feature_importances/shapley/shapley_values_%s_*.csv'%(path, region), recursive = True)
        for file in files:
            print(file)

            # Load feature importances for all instances
            data_df = pds.read_csv(file, sep = ',', index_col = 0)
            data_df = data_df.reset_index(names = 'input_names')
            data_df['input_names_long'] = input_names_long

            # Sort for the highest importances
            data_df = data_df.sort_values('importances', ascending = False)

            print(data_df)

            # Determine the output variable indices from the filename
            filename = file.split('/')[-1]
            output_indices = filename.split('_')
            output_indices = output_indices[3:] # [0] = shapely, [1] = values, [2] is region
            output_indices[-1] = output_indices[-1][:-4] # Strips .csv off the last entry
            print(output_indices)
            outputs = [output_names[int(ind)] for ind in output_indices]
            outputs_long = [output_names_long[int(ind)] for ind in output_indices]
            print(outputs)

            # Construct title and figure name
            title = ' Shapely Value Importances for Globe'  if args.subset is None else ' Shapely Value Importances for %s'%region.title()
            title = ', '.join(outputs_long) + title if len(outputs_long) < 5 else title[1:] # Strips out the white space at the start
            
            savename = 'shapely_importances_barplot_global_' if args.subset is None else 'shapely_importances_barplot_%s_'%region
            savename = savename + '_'.join(outputs) + '.png'
            print(title, savename)

            # Make bar plots of mean importances; top 10 variables
            make_barplot(
                data_df['importances'][:10], 
                data_df['input_names_long'][:10], 
                bars_std = None,
                title = title, 
                ylabel = 'Shapely Importances', 
                path = args.figure_path, 
                savename = savename,
            )

            file_new = file[:-4] # Strip off the .csv
            with Dataset(f"{file_new}.nc", 'r') as nc:
                shap_values = shap.Explanation(
                    values = nc.variables["shap_values"][:],
                    data = nc.variables["original_feature"][:],
                    base_values = np.nanmean(nc.variables["original_feature"][:]),
                    feature_names = input_names_long,
                    output_names = outputs_long,
                )
       
            # Construct title and figure name for the beeswarm plot
            title = 'Shapely Values of over the Globe for '%(outputs_long)  if args.subset is None else 'Shapely Values over %s for '%(region.title())
            title = title + ', '.join(outputs_long) if len(outputs_long) < 5 else title
            
            savename = 'shapely_beeswarm_global_' if args.subset is None else 'shapely_beeswarm_%s_'%region
            savename = savename + '_'.join(outputs) + '.png'

            # Make SHAP Beeswarm plot
            fig, ax = plt.subplots(figsize = (10, 10), nrows = 1, ncols = 1)
            bsw = shap.plots.beeswarm(
                shap_values,
                max_display = 10,
                s = 10,
                color = shap.plots.colors.red_blue,
                ax = ax,
                show = False,
                color_bar = True,
                plot_size = None, 
                group_remaining_features = False,
            )

            ax.set_title(title, fontsize = 12)

            for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
                i.set_size(12)

            # Save the figures
            plt.savefig('%s/%s'%(args.figure_path, savename), bbox_inches = 'tight')
            plt.show(block = False)


            # Make a SHAP decision plot
            # Construct title and figure name for the beeswarm plot
            title = 'SHAP Decision Trajectory for Inputs over the Globe for '%(outputs_long) if args.subset is None else 'SHAP Decision Trajectory for Inputs over %s for '%(region.title())
            title = title + ', '.join(outputs_long) if len(outputs_long) < 5 else title

            savename = 'shapely_decision_plot_global_' if args.subset is None else 'shapely_decision_plot_%s_'%region
            savename = savename + '_'.join(outputs) + '.png'

            # Make SHAP Beeswarm plot
            fig, ax = plt.subplots(figsize = (10, 10), nrows = 1, ncols = 1)
            dcp = shap.plots.decision(
                shap_values.base_values,
                shap_values.values,
                shap_values.data,
                feature_names = input_names_long,
                feature_display_range = slice(-1, -10, -1),
                # ax = ax,
                show = False,
                color_bar = True,
            )

            ax.set_title(title, fontsize = 12)

            for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
                i.set_size(12)

            # Save the figures
            plt.savefig('%s/%s'%(args.figure_path, savename), bbox_inches = 'tight')
            plt.show(block = False)


            # May make a SHAP heatmap and decision plot
            # Construct title and figure name for the beeswarm plot
            title = 'SHAP Heatmap for Global Inputs for '%(outputs_long) if args.subset is None else 'SHAP Heatmap for %s Inputs for '%(region.title())
            title = title + ', '.join(outputs_long) if len(outputs_long) < 5 else title

            savename = 'shapely_heatmap_global_' if args.subset is None else 'shapely_heatmap_%s_'%region
            savename = savename + '_'.join(outputs) + '.png'

            # Make SHAP Beeswarm plot
            fig, ax = plt.subplots(figsize = (10, 10), nrows = 1, ncols = 1)
            hmp = shap.plots.heatmap(
                shap_values,
                max_display = 10,
                ax = ax,
                show = False,
            )

            ax.set_title(title, fontsize = 12)

            for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
                i.set_size(12)

            # Save the figures
            plt.savefig('%s/%s'%(args.figure_path, savename), bbox_inches = 'tight')
            plt.show(block = False)
                  

    # Make the case study plots if requested
    if args.make_case_studies:
        # Turn the start day of the case study into a datetime
        case_study_start = pd.to_datetime(args.case_study_start_date)
        case_study_start = case_study_start.to_pydatetime()

        case_study_end = case_study_start + timedelta(days = forecast_length)

        # Determine what rotation the predictions are in
        for key in test_years.keys():
            if case_study_start.year in test_years[key]:
                rot = key

        if rot in ["single_run", "swin", "unet"]:
            # Note all three have the same test years, 
            # so the above loop takes the last one it iterates over (unet)
            # So select out the correct one of the three
            if args.additional_model == "unet":
                rot = "unet"
            elif args.additional_model == "vit":
                rot = "swin"
            else:
                rot = "single_run" 

        pred_path = path_to_rotation[rot]

        # Variables to plot for case study
        variables_to_plot = ['temperature', 'dewpoint',
                             'precipitation', 'precipitation_30day', 
                             'evaporation', 'potential_evaporation', 
                             'ndvi', 'evi', 
                             'lai', 'fpar', 
                             'soil_moisture_1', 'soil_moisture_2', 
                            #  'fdii1', 'fdii2', 
                             'sesr',
                             ]
        
        if args.nprocesses > 1:
            # Use multiprocessing to make case study plots for multiple variables simultaneously

            # Set parameters for the case study plots
            param_args = [(args, variable, case_study_start, case_study_end, pred_path, False) for variable in variables_to_plot]

            # Make case study plots with nprocesses
            with mp.Pool(args.nprocesses) as pool:
                data = pool.starmap(make_case_study_plots, param_args)
        else:
            # Make the case study plots one variable at a time
            for variable in tqdm(variables_to_plot):
                make_case_study_plots(args, variable, case_study_start, case_study_end, pred_path, verbose = True)


    if args.appendix_figure:
        from pyhdf.SD import SD, SDC
        from netCDF4 import Dataset
        import pandas as pds

        # Collect the land cover type data
        file = SD('../../modis/raw/MCD12C1.A2022001.061.2023244164746.hdf', SDC.READ)
        print(file.datasets())

        # Collect the data
        data_holder = file.select('Majority_Land_Cover_Type_1')
        print(data_holder.attributes())
        print(data_holder.info())

        # Land cover types
        # lct = data_holder.attributes().keys()
        lct = np.array([key for key in data_holder.attributes().keys()])
        print(lct[4:])

        data = data_holder.get()
        data = np.array(data)

        # Obtain the latitude and longitudes
        resolution = 0.05
        lat = np.arange(-90, 90, resolution)
        lat = lat[::-1]
        lon = np.arange(-180, 180, resolution)

        # Subset to the plotted domain
        lat_ind = np.where((lat >= -42) & (lat <= 42))[0]
        lon_ind = np.where((lon >= -30) & (lon <= 55))[0]

        lat = lat[lat_ind]; lon = lon[lon_ind]
        data = data[lat_ind,:]
        data = data[:,lon_ind]
        
        # Make lat and lon 2D for plotted
        lon, lat = np.meshgrid(lon, lat)

        # Make the regional/land cover plot
        # print(Dataset('../../modis/raw/MCD12C1.A2022001.061.2023244164746.hdf', 'r'))
        savename = 'africa_regional_map.png'
        create_regional_boxes(
            data, 
            lat, 
            lon, 
            lct[4:], 
            savename = savename, 
            path = args.figure_path,
        )

        # Define the different experiments for the appendix figure
        experiments = ['convT', 'upsampling', 'ps_no_phys', 'ps_phys']
        # Figure titles
        titles = ['Convolutional Transpose\nNo Physics Constraints', 
                  'UpSampling\nNo Physics Constraints', 
                  'PixelShuffle\nNo Physics Constraints',
                  'PixelShuffle\nwith Physics Constraints']

        # Turn the start day of the case study into a datetime
        case_study_start = pd.to_datetime(args.case_study_start_date)
        case_study_start = case_study_start.to_pydatetime()

        # Initialize figure
        fig_proj = ccrs.PlateCarree()
        fig = plt.figure(figsize = [25, 20])
        gs = fig.add_gridspec(nrows = 3, ncols = 4, hspace = 0.18, wspace = 0.08)# , height_ratios = [1, 3, 3])
        gs_sub = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec = gs[0,:], wspace = 0.13)
        # axes = gs.subplots(subplot_kw = {'projection': fig_proj})
        # fig, axes = plt.subplots(figsize = [20, 25], nrows = 3, ncols = len(experiments), 
                                #  subplot_kw = {'projection': fig_proj})
        # plt.subplots_adjust(hspace = -0.60)

        # Define a function to determine metrics for stiping artifacts
        def stripe_metrics(variable, latitude_weights = 1, kmin = 1):
            """
            Determine metrics for striping artifacts based on 2D FFTs
            Vertical stripes put energy in kx = 0 at ky >= kmin.

            Striping metrics:
            stripe_fraction: energy (kx = 0, ky>=kmin) / energy (all modes)
            stripe_amp: Root mean square (RMS) of the lon-mean of the meridionally demeaned field
                        (i.e., the amplitude of the column pattern in variable units)
            strip_ratio: stripe_amp / RMS of meridionally-demeaned field

            This code is heavily based off code produced by Claude
            """
            T, I, J = variable.shape

            # Broadcast latitude weights into a grid if only an int is given
            if isinstance(latitude_weights, int):
                latitude_weights = np.ones((I, J)) * latitude_weights

            # Longitude-mean column profile vs total
            var0 = variable - variable.mean(axis = 1, keepdims = True)
            column = (var0 * latitude_weights[None,:]).sum(axis = -1)
            amp_t = np.sqrt(column ** 2).mean(axis = 1)
            tot_t = np.sqrt(((var0**2) * latitude_weights[None,:]).sum(axis = (1, 2))) / J

            # 2D Spectrum (weight applied before FFT)
            var_weighted = (variable - variable.mean(axis = (1, 2), keepdims = True)) * np.sqrt(latitude_weights)[None,:]

            F = np.abs(np.fft.fft2(var_weighted)) ** 2
            F[:,0,0] = 0
            ky = np.abs(np.fft.fftfreq(I) * I)
            tot = F.sum(axis = (1, 2))
            print((ky > kmin).shape)
            # Determine vertical striping power 
            stripe = F[:,:,0][:,ky > kmin].sum(axis = -1)

            frac_t = np.where(tot > 0, stripe / tot, np.nan)

            return dict(
                stripe_fraction = np.nanmean(frac_t), 
                stripe_amp = amp_t.mean(), 
                stripe_ratio = np.nanmean(amp_t / np.where(tot_t > 0, tot_t, np.nan)), 
                stripe_fraction_t = frac_t, 
                stripe_amp_t = amp_t,
            )
        
        # Load latitude weights
        latitude_weights, lat, _ = load_lat_weights(filename = "lat_and_lons.nc", path = args.data_path)

        # Some constants
        g = 9.80665
        rho_w = 1000

        # Goal: To make one column of the appendix for each of the experiment, 
        # which can be easily combined in OmniGraffle (and reduces loading too much information at once)
        for n, experiment in enumerate(experiments):
            # Load in rmse skill metrics
            rotation_path = {0: '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/%s/'%experiment,
                             'single_run': '/ourdisk/hpc/ai2es/sedris/droughtformer_project/results/%s/'%experiment}

            directories = glob('%s/%s/forecasts/*'%(args.prediction_path, experiment), recursive = True)
            directories = new_sort(directories)[:-1]
            striping_ratio = []; striping_fraction = []; striping_amp = []; mr = []; dpr = []
            for direct in tqdm(directories, desc = "Evaluating striping artifacts and residuals"):
                filenames = glob('%s/*'%direct, recursive = True)
                sm = []; sp = []; q = []; e = []; tp = []
                for file in np.sort(filenames):
                    with Dataset(file, 'r') as nc:
                        sm.append(nc.variables['swvl1'][0,:,:])
                        q.append(nc.variables['q_tot'][0,:,:,:])
                        sp.append(nc.variables['sp'][0,:,:])
                        e.append(nc.variables['e'][0,:,:])
                        tp.append(nc.variables['tp'][0,:,:])

                sm = np.array(sm); q = np.array(q); sp = np.array(sp); e = np.array(e); tp = np.array(tp)

                # Calculate striping metrics
                striping_metrics = stripe_metrics(sm, latitude_weights)
                striping_ratio.append(striping_metrics["stripe_ratio"])
                striping_amp.append(striping_metrics["stripe_amp_t"])
                striping_fraction.append(striping_metrics["stripe_fraction_t"])

                # Compute residual dry pressure
                twc = (0.5 * (q[:,0,...] + q[:,1,...]) * 30000) # Note only two pressure levels are provided (500 and 200 mb), the differnce of which is 300 mb; q is already in units of kg kg^-1 (unitless)
                dp = sp - twc  
                dp = np.nanmean(dp * latitude_weights, axis = (-2, -1)) # Weighted mean
                dp_residual = np.diff(dp, axis = 0)
                dpr.append(dp_residual)

                # Compute residual moisture
                twc = (0.5 * (q[:,0,...] + q[:,1,...]) * 6500) * rho_w # Average thickness in m; Units of kg m^-2
                net_moisture = (e[:-1] - tp[:-1]) * rho_w / 1000 # Units of kg m^-2
                dq = np.diff(twc, axis = 0)
                moisture_residual = dq - net_moisture
                moisture_residual = np.nanmean(moisture_residual * latitude_weights, axis = (-2, -1))
                mr.append(moisture_residual)
                # print(experiment, striping_metrics)
                # print(experiment, dp_residual, moisture_residual)

            mr_dict = pds.DataFrame(np.array(mr))
            mr_dict.to_csv('%s/%s/moisture_residuals.csv'%(args.prediction_path, experiment))
            print(experiment, mr_dict.mean(axis = 0))

            dpr_dict = pds.DataFrame(np.array(dpr))
            dpr_dict.to_csv('%s/%s/dry_mass_residuals.csv'%(args.prediction_path, experiment))
            print(experiment, dpr_dict.mean(axis = 0))

            print(experiment, np.mean(striping_ratio))
            stripe_amp_dict = pds.DataFrame(np.array(striping_amp))
            stripe_amp_dict.to_csv('%s/%s/striping_ampt_residuals.csv'%(args.prediction_path, experiment))
            print(experiment, stripe_amp_dict.mean(axis = 0))
            stripe_fraction_dict = pds.DataFrame(np.array(striping_fraction))
            stripe_fraction_dict.to_csv('%s/%s/striping_fraction_residuals.csv'%(args.prediction_path, experiment))
            print(experiment, stripe_fraction_dict.mean(axis = 0))


            metric_list, clim_list, persist_list = load_metrics(rotations, 
                                                                all_dates, 
                                                                test_years, 
                                                                subset = 'africa', 
                                                                forecast_length = forecast_length, 
                                                                path_to_data = args.prediction_path, 
                                                                paths_to_rotation = rotation_path)
            
            rmse_skill = metric_list['rmse_swvl1']
            rmse_clim_skill = clim_list['rmse_swvl1']
            rmse_persist_skill = persist_list['rmse_swvl1']

            # Load in 30 day forecasts
            filename = '%s/%s/forecasts/%04d-%02d-%02dT00Z/pred_%04d-%02d-%02dT00Z_%03d.nc'%(args.prediction_path,
                                                                                             experiment,
                                                                                             case_study_start.year,
                                                                                             case_study_start.month,
                                                                                             case_study_start.day,
                                                                                             case_study_start.year,
                                                                                             case_study_start.month,
                                                                                             case_study_start.day,
                                                                                             int(24*30))
            
            with Dataset(filename, 'r') as nc:
                forecast_30day = nc.variables['swvl1'][0,:,:]

                # q = nc.variables['q_tot'][:]
                # sp = nc.variables['sp'][:]
                # e = nc.variables['e'][:]
                # tp = nc.variables['tp'][:]

                # Obtain the forecast time if it is needed
                time_30day_pred = nc.variables['time'][:]
                time_30day_pred = datetime(1900,1,1) + timedelta(hours = time_30day_pred.item())

                # Collect lon and lat data
                lat = nc.variables['latitude'][:]
                lon = nc.variables['longitude'][:]

                # Reverse the lattitude (so the maps appears the right way up)
                lat = lat[::-1]

                # Grid the lon and lat data
                lon, lat = np.meshgrid(lon, lat)

            # filename = '%s/%s/forecasts/%04d-%02d-%02dT00Z/pred_%04d-%02d-%02dT00Z_%03d.nc'%(args.prediction_path,
            #                                                                                  experiment,
            #                                                                                  case_study_start.year,
            #                                                                                  case_study_start.month,
            #                                                                                  case_study_start.day,
            #                                                                                  case_study_start.year,
            #                                                                                  case_study_start.month,
            #                                                                                  case_study_start.day,
            #                                                                                  int(24*(30+1)))
            # with Dataset(filename, 'r') as nc:
            #     q_later = nc.variables['q_tot'][:]
            #     sp_later = nc.variables['sp'][:]


            # striping_metrics = stripe_metrics(forecast_30day, lat, latitude_weights)
            # # Compute residual dry pressure
            # twc = (0.5 * (q[:,0,...] + q[:,1,...]) * 30000).sum(axis = 1) # Note only two pressure levels are provided (500 and 200 mb), the differnce of which is 300 mb; q is already in units of kg kg^-1 (unitless)
            # twc_later = (0.5 * (q_later[:,0,...] + q_later[:,1,...]) * 30000).sum(axis = 1)
            # dp = sp - twc  
            # dp = np.nanmean(dp * latitude_weights, axis = (-2, -1)) # Weighted mean
            # dp_later = sp_later - twc_later
            # dp_later = np.nanmean(dp_later * latitude_weights, axis = (-2, -1)) # Weighted mean
            # dp_residual = dp_later - dp

            # # Compute residual moisture
            # twc = (0.5 * (q[:,0,...] + q[:,1,...]) * 6500).sum(axis = 1) # Average thickness in m
            # twc_later = (0.5 * (q_later[:,0,...] + q_later[:,1,...]) * 6500).sum(axis = 1)
            # net_moisture = (e - tp) * rho_w / 1000 # Units of kg m^-2
            # dq = (twc_later - twc) * rho_w # Units of kg m^-2
            # moisture_residual = dq - net_moisture
            # moisture_residual = np.nanmean(moisture_residual * latitude_weights, axis = (-2, -1))
            # print(experiment, " 30 day prediction ", striping_metrics)
            # print(experiment, " 30 day prediction ", dp_residual, moisture_residual)

            # Load in 60 day forecasts
            filename = '%s/%s/forecasts/%04d-%02d-%02dT00Z/pred_%04d-%02d-%02dT00Z_%03d.nc'%(args.prediction_path,
                                                                                             experiment,
                                                                                             case_study_start.year,
                                                                                             case_study_start.month,
                                                                                             case_study_start.day,
                                                                                             case_study_start.year,
                                                                                             case_study_start.month,
                                                                                             case_study_start.day,
                                                                                             int(24*60))
            
            with Dataset(filename, 'r') as nc:
                forecast_60day = nc.variables['swvl1'][0,:,:]

                # q = nc.variables['q_tot'][:]
                # sp = nc.variables['sp'][:]
                # e = nc.variables['e'][:]
                # tp = nc.variables['tp'][:]

                # Obtain the forecast time if it is needed
                time_60day_pred = nc.variables['time'][:]
                time_60day_pred = datetime(1900,1,1) + timedelta(hours = time_60day_pred.item())

            # filename = '%s/%s/forecasts/%04d-%02d-%02dT00Z/pred_%04d-%02d-%02dT00Z_%03d.nc'%(args.prediction_path,
            #                                                                                  experiment,
            #                                                                                  case_study_start.year,
            #                                                                                  case_study_start.month,
            #                                                                                  case_study_start.day,
            #                                                                                  case_study_start.year,
            #                                                                                  case_study_start.month,
            #                                                                                  case_study_start.day,
            #                                                                                  int(24*(60+1)))
            
            # with Dataset(filename, 'r') as nc:
            #     q_later = nc.variables['q_tot'][:]
            #     sp_later = nc.variables['sp'][:]

            # striping_metrics = stripe_metrics(forecast_60day, lat, latitude_weights)
            # # Compute residual dry pressure
            # twc = (0.5 * (q[:,0,...] + q[:,1,...]) * 30000).sum(axis = 1) # Note only two pressure levels are provided (500 and 200 mb), the differnce of which is 300 mb; q is already in units of kg kg^-1 (unitless)
            # twc_later = (0.5 * (q_later[:,0,...] + q_later[:,1,...]) * 30000).sum(axis = 1)
            # dp = sp - twc  
            # dp = np.nanmean(dp * latitude_weights, axis = (-2, -1)) # Weighted mean
            # dp_later = sp_later - twc_later
            # dp_later = np.nanmean(dp_later * latitude_weights, axis = (-2, -1)) # Weighted mean
            # dp_residual = dp_later - dp

            # # Compute residual moisture
            # twc = (0.5 * (q[:,0,...] + q[:,1,...]) * 6500).sum(axis = 1) # Average thickness in m
            # twc_later = (0.5 * (q_later[:,0,...] + q_later[:,1,...]) * 6500).sum(axis = 1)
            # net_moisture = (e - tp) * rho_w / 1000 # Units of kg m^-2
            # dq = (twc_later - twc) * rho_w # Units of kg m^-2
            # moisture_residual = dq - net_moisture
            # moisture_residual = np.nanmean(moisture_residual * latitude_weights, axis = (-2, -1))
            # print(experiment, " 60 day prediction ", striping_metrics)
            # print(experiment, " 60 day prediction ", dp_residual, moisture_residual)

            # Add data to the plot
                
            # Add the metric data
            ax = fig.add_subplot(gs_sub[0,n])
            plot_metric_on_existing_figure(ax,
                                           rmse_skill, 
                                           np.arange(1, rmse_skill.shape[1]+1), 
                                           'rmse', 
                                           'swvl1', 
                                           titles[n],
                                           climatology = rmse_clim_skill,
                                           persistence = rmse_persist_skill, 
                                           add_label = True if n == 0 else False,
                                           add_variation = True)

            # Set colorbar information
            cmin = 0; cmax = 55; cint = (cmax - cmin)/20
            clevs = np.arange(cmin, cmax + cint, cint)
            nlevs = len(clevs)
            cmap  = plt.get_cmap(name = 'BrBG', lut = nlevs)
            
            # Add the 30 day forecast
            ax = fig.add_subplot(gs[1,n], projection = fig_proj)
            cs = plot_map_on_existing_figure(ax,
                                            forecast_30day, 
                                            lat, 
                                            lon, 
                                            cmap,
                                            vmin = cmin,
                                            vmax = cmax,
                                            ylabel = '30 Day Forecast',
                                            set_lat_ticks = True if n == 0 else False,
                                            set_lon_ticks = False)
                
            # Add the 60 day forecast
            ax = fig.add_subplot(gs[2,n], projection = fig_proj)
            cs = plot_map_on_existing_figure(ax,
                                            forecast_60day, 
                                            lat, 
                                            lon, 
                                            cmap,
                                            vmin = cmin,
                                            vmax = cmax,
                                            ylabel = '60 Day Forecast',
                                            set_lat_ticks = True if n == 0 else False,
                                            set_lon_ticks = True)

        # Make the colorbar
        
        # Set the colorbar size and location
        cbax = fig.add_axes([0.910, 0.110, 0.020, 0.50]) # Settings for a single row

        # # Make the colorbar
        cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap, extend = 'max', orientation = 'vertical')

        # # Make the colorbar label
        cbar.ax.set_ylabel(r'Soil Moisture [m$^3$ m$^{-3}$]', fontsize = 22)

        # Set the colorbar tick size
        for i in cbar.ax.yaxis.get_ticklabels():
            i.set_size(22)

        filename = 'appendix_figure.png'
        plt.savefig('%s/%s'%(args.figure_path, filename))
            
        
        


    
