"""Set of functions for general plotting purposes

Functions designed to create different types of figures to analyze predictive skill ML models
"""

import numpy as np
from typing import Tuple
from scipy import fft
from datetime import datetime, timedelta
from functools import partial
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib import colorbar as mcolorbar
from netCDF4 import Dataset
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
import cartopy.io.shapereader as shpreader
from itertools import product
from matplotlib import gridspec
from matplotlib import patches
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.dates import YearLocator, MonthLocator, DateFormatter
import matplotlib.dates as mdates
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from path_to_raw_datasets import get_var_shortname
from metric_calculations import calculate_acc_in_space, calculate_rmse_in_space
from utils import least_squares, new_sort

# Shortened versions of variable names
variables = {
    '200 mb u': 'U Wind', '500 mb u': 'U Wind',
    '200 mb v': 'V Wind', '500 mb v': 'V Wind',
    '200 mb z': 'Geopotential', '500 mb z': 'Geopotential',
    '200 mb q_tot': 'Total Specific Humidity', '500 mb q_tot': 'Total Specific Humidity',
    'tair': 'Temperature',
    'sp': 'Pressure',
    'd2m': 'Dewpoint Temperature',
    'tp': 'Precipitation', 'tp_7d': 'Precipitation', 'tp_14d': 'Precipitation', 'tp_30d': 'Precipitation',
    'e': 'Evaporation',
    'evi': 'EVI',
    'ndvi': 'NDVI',
    'lai': 'LAI',
    'fpar': 'fPAR',
    'pev': 'Potential Evaporation',
    'cvh': 'High Vegetation Coverage',
    'cvl': 'Low Vegetation Coverage',
    'ssr': 'Net Shortwave Radiation',
    'ws': 'Wind Speed',
    'fg10': 'Wind Gusts',
    'swvl1': 'Soil Moisture', 'swvl2': 'Soil Moisture', 'swvl3': 'Soil Moisture', 'swvl4': 'Soil Moisture',
    'fdii1': 'FDII', 'fdii2': 'FDII', 'fdii3': 'FDII', 'fdii4': 'FDII',
    'sesr': 'SESR'
}

# Variable full names
full_names = {
    '200 mb u': '200 mb U Wind', '500 mb u': '500 mb U Wind',
    '200 mb v': '200 mb V Wind', '500 mb v': '500 mb V Wind',
    '200 mb z': '200 mb Geopotential', '500 mb z': '500 mb Geopotential',
    '200 mb q_tot': '200 mb Total Specific Humidity', '500 mb q_tot': '500 mb Total Specific Humidity',
    'tair': '2 Metre Temperature',
    'sp': 'Surface Pressure',
    'd2m': '2 Metre Dewpoint Temperature',
    'tp': '1 Day Accumulated Precipitation', 
    'tp_7d': '7 Day Accumulated Precipitation', 
    'tp_14d': '14 Day Accumulated Precipitation',
    'tp_30d': '30 Day Accumulated Precipitation',
    'e': '1 Day Accumulated Evaporation',
    'pev': '1 Day Accumulated Potential Evaporation',
    'evi': 'EVI', 'ndvi': 'NDVI', 'lai': 'LAI', 'fpar': 'fPAR',
    'cvh': 'High Vegetation Coverage',
    'cvl': 'Low Vegetation Coverage',
    'ssr': 'Net Surface Shortwave Radiation',
    'ws': '2 Metre Wind Speed',
    'fg10': '10 Metre Wind Gusts',
    'swvl1': '0 - 10 cm Soil Moisture', 
    'swvl2': '10 - 40 cm Soil Moisture', 
    'swvl3': '40 - 100 cm Soil Moisture', 
    'swvl4': '100 - 200 cm Soil Moisture',
    'fdii1': '0 - 10 cm FDII', 
    'fdii2': '10 - 40 cm FDII', 
    'fdii3': '40 - 100 cm FDII', 
    'fdii4': '100 - 200 cm FDII',
    'sesr': 'SESR'
}

# Predefined information on variable units
units = {
    '200 mb u': r'm s$^{-1}$', '500 mb u': r'm s$^{-1}$',
    '200 mb v': r'm s$^{-1}$', '500 mb v': r'm s$^{-1}$',
    '200 mb z': r'm$^2$ s$^{-2}$', '500 mb z': r'm$^2$ s$^{-2}$',
    '200 mb q_tot': r'kg kg$^{-1}$', '500 mb q_tot': r'kg kg$^{-1}$',
    'tair': 'K',
    'sp': 'Pa',
    'd2m': 'K',
    'tp': 'mm', 'tp_7d': 'mm', 'tp_14d': 'mm', 'tp_30d': 'mm',
    'e': 'mm',
    'pev': 'mm',
    'evi': 'unitless', 'ndvi': 'unitless', 'lai': 'unitless', 'fpar': 'unitless',
    'cvh': 'unitless', 'cvl': 'unitless',
    'ssr': r'J m$^{-2}$',
    'ws': r'm s$^{-1}$',
    'fg10': r'm s$^{-1}$',
    # 'swvl1': r'kg m$^{-2}$', 'swvl2': r'kg m$^{-2}$', 'swvl3': r'kg m$^{-2}$', 'swvl4': r'kg m$^{-2}$',
    'swvl1': r'm$^3$ m$^{-3}$', 'swvl2': r'm$^3$ m$^{-3}$', 'swvl3': r'm$^3$ m$^{-3}$', 'swvl4': r'm$^3$ m$^{-3}$',
    'fdii1': 'unitless', 'fdii2': 'unitless', 'fdii3': 'unitless', 'fdii4': 'unitless',
    'sesr': 'unitless'
}

# Predefined color information for maps
color_information = {
    '200 mb u': {'climits': [-60, 60], 'climits_metric': [3, 20], 'hist_values': [-25, 65.5], 'max_counts': 350, 'cname': 'PuOr'}, 
    '500 mb u': {'climits': [-40, 40], 'climits_metric': [3, 15], 'hist_values': [-20, 40.5], 'max_counts': 300, 'cname': 'PuOr'},
    '200 mb v': {'climits': [-35, 35], 'climits_metric': [3, 25], 'hist_values': [-30, 35.5], 'max_counts': 800, 'cname': 'PuOr'}, 
    '500 mb v': {'climits': [-30, 30], 'climits_metric': [3, 15], 'hist_values': [-30, 30.5], 'max_counts': 800, 'cname': 'PuOr'},
    '200 mb z': {'climits': [110000, 125000], 'climits_metric': [0, 3000], 'hist_values': [112000, 124500], 'max_counts': 800, 'cname': 'RdBu_r'}, 
    '500 mb z': {'climits': [49000, 59000], 'climits_metric': [0, 2000], 'hist_values': [51000, 58500], 'max_counts': 800, 'cname': 'RdBu_r'},
    '200 mb q_tot': {'climits': [0, 1.5e-4], 'climits_metric': [1e-5, 8e-5], 'hist_values': [0, 0.00055], 'max_counts': 800, 'cname': 'BrBG'}, 
    '500 mb q_tot': {'climits': [0, 0.004], 'climits_metric': [0.0005, 0.0020], 'hist_values': [0, 0.0085], 'max_counts': 600, 'cname': 'BrBG'},
    'tair': {'climits': [210, 330], 'climits_metric': [0.5, 4.5], 'hist_values': [276, 313], 'max_counts': 150, 'cname': 'RdBu_r'},
    'sp': {'climits': [80000, 105000], 'climits_metric': [1000, 4000], 'hist_values': [70000, 105900], 'max_counts': 700, 'cname': 'RdBu_r'},
    'd2m':  {'climits': [200, 320], 'climits_metric': [0.5, 7.5], 'hist_values': [271, 303], 'max_counts': 150, 'cname': 'BrBG'}, # Fine tune
    'tp': {'climits': [0, 10.0], 'climits_metric': [2.0, 10.0], 'hist_values': [0, 65.0], 'max_counts': 600, 'cname': 'Greens'}, # Max color count, if used, is around 600 - 700
    'tp_7d': {'climits': [0, 10.0], 'climits_metric': [2.0, 25.0], 'hist_values': [0, 350.0], 'max_counts': 1000, 'cname': 'Greens'}, # Fine tune
    'tp_14d': {'climits': [0, 200.0], 'climits_metric': [2.0, 25.0], 'hist_values': [0, 750.0], 'max_counts': 1000, 'cname': 'Greens'}, # Fine tune
    'tp_30d': {'climits': [0, 300.0], 'climits_metric': [2.0, 100.0], 'hist_values': [0, 440.0], 'max_counts': 200, 'cname': 'Greens'},
    'e': {'climits': [-5.0, 5.00], 'climits_metric': [0.1, 1.5], 'hist_values': [-2.0, 7.0], 'max_counts': 150, 'cname': 'BrBG'}, 
    'pev': {'climits': [0, 15.0], 'climits_metric': [0.5, 3.5], 'hist_values': [0, 18.0], 'max_counts': 150, 'cname': 'BrBG_r'}, 
    'evi': {'climits': [0, 0.6], 'climits_metric': [0.01, 0.1], 'hist_values': [0, 0.6], 'max_counts': 100, 'cname': 'BrBG'}, ### FINE TUNE
    'ndvi': {'climits': [0, 1.0], 'climits_metric': [0.01, 0.13], 'hist_values': [0, 1.0], 'max_counts': 100, 'cname': 'BrBG'}, ### FINE TUNE
    'fpar': {'climits': [0, 1.0], 'climits_metric': [0.01, 0.3], 'hist_values': [0, 0.9], 'max_counts': 100, 'cname': 'BrBG'}, ### FINE TUNE
    'lai': {'climits': [0, 4.5], 'climits_metric': [0.0001, 0.9], 'hist_values': [0, 4.5], 'max_counts': 100, 'cname': 'BrBG'}, ### FINE TUNE  
    'cvh': {'climits': [0, 1.0], 'climits_metric': [0.030, 0.40], 'cname': 'BrBG'},
    'cvl': {'climits': [0, 1.0], 'climits_metric': [0.030, 0.30], 'cname': 'BrBG'}, 
    'ssr': {'climits': [0, 30000000], 'cname': 'Reds'}, # Fine tune
    'ws':  {'climits': [0, 20], 'cname': 'PuOr'}, # Fine tune
    'fg10': {'climits': [0, 25], 'cname': 'PuOr'}, # Fine tune
    # 'swvl1': {'climits': [0, 0.8], 'climits_metric': [2.1, 6.65], 'hist_values': [0, 45.5], 'max_counts': 150, 'cname': 'BrBG'},
    'swvl1': {'climits': [0, 55], 'climits_metric': [2.1, 6.65], 'hist_values': [0, 45.5], 'max_counts': 150, 'cname': 'BrBG'}, # Max color count, if used, is around 25
    'swvl2': {'climits': [0, 55], 'climits_metric': [2.1, 25.5], 'hist_values': [0, 55.5], 'max_counts': 400, 'cname': 'BrBG'},
    'swvl3': {'climits': [0, 55], 'climits_metric': [2.1, 18.0], 'hist_values': [0, 45.5], 'max_counts': 300, 'cname': 'BrBG'},
    'swvl4': {'climits': [0, 55], 'climits_metric': [2.1, 24.0], 'hist_values': [0, 45.5], 'max_counts': 300, 'cname': 'BrBG'},
    'fdii1': {'climits': [0, 50], 'climits_metric': [0.1, 10.0], 'hist_values': [0, 20.5], 'max_counts': 1000, 'cname': 'Spectral_r'},
    'fdii2': {'climits': [0, 50], 'climits_metric': [0.1, 10.0], 'hist_values': [0, 20.5], 'max_counts': 1000, 'cname': 'Spectral_r'},
    'fdii3': {'climits': [0, 50], 'climits_metric': [0.1, 8.0], 'hist_values': [0, 20.5], 'max_counts': 1000, 'cname': 'Spectral_r'},
    'fdii4': {'climits': [0, 50], 'climits_metric': [0.1, 8.0], 'hist_values': [0, 20.5], 'max_counts': 1000, 'cname': 'Spectral_r'},
    'sesr': {'climits': [-3.0, 3.0], 'climits_metric': [0.0, 3.0], 'hist_values': [-3, 3], 'max_counts': 500, 'cname': 'BrBG'} 
}

# Predefined information on subset regions
subset_information = {
    'africa': {'map_extent': [-35, 35, 335, 53], 'wspace': 0.18, 'hspace': -0.40, 'hspace_anomaly': 0.15, 'wspace_metric': 0.17,
            #    'colorbar_coord': [[0.925, 0.535, 0.020, 0.21], [0.925, 0.235, 0.020, 0.21]],
               'colorbar_coord': [[0.105, 0.355, 0.60, 0.020], [0.725, 0.355, 0.185, 0.020]], 
            #    'colorbar_coord_anomaly': [[0.925, 0.565, 0.020, 0.26], [0.925, 0.165, 0.020, 0.26]], 
               'colorbar_coord_anomaly': [[0.105, 0.325, 0.53, 0.020], [0.670, 0.325, 0.23, 0.020]], 
               'colorbar_coord_metric': [0.330, 0.34, 0.015]},
    'conus': {'map_extent': [24, 55, 230, 300], 'wspace': 0.18, 'hspace': -0.70, 'hspace_anomaly': -0.60, 'wspace_metric': 0.17,
              'colorbar_coord': [[0.925, 0.525, 0.020, 0.12], [0.925, 0.345, 0.020, 0.12]], 
              'colorbar_coord_anomaly': [[0.925, 0.515, 0.020, 0.175], [0.925, 0.295, 0.020, 0.175]], 
              'colorbar_coord_metric': [0.395, 0.34, 0.015]},
    'south central': {'map_extent': [29, 36, 258, 274], 'wspace': 0.18, 'wspace_metric': 0.17}
}

# Predefined information on anomaly maps
anomaly_plotting_information = {
    'tair':  {'climits': [-15, 15], 'cint': 3,'difference_climits': [-6, 6], 'color_true': '#8C000F', 'color_pred': '#DC143C'},
    'd2m':  {'climits': [-15, 15], 'cint': 5,'difference_climits': [-10, 10], 'color_true': '#054907', 'color_pred': '#15B01A'}, # Fine tune
    'tp': {'climits': [-30, 30], 'cint': 10, 'difference_climits': [-30, 30], 'color_true': '#054907', 'color_pred': '#15B01A'}, # Max color count, if used, is around 600 - 700
    'tp_30d': {'climits': [-100, 100], 'cint': 75, 'difference_climits': [-150, 150], 'color_true': '#054907', 'color_pred': '#15B01A'},
    'e': {'climits': [-3.0, 3.0], 'cint': 1, 'difference_climits': [-2.0, 2.0], 'color_true': '#00008B', 'color_pred': '#069AF3'}, 
    'pev': {'climits': [-8.0, 8.0], 'cint': 2, 'difference_climits': [-4.0, 4.0], 'color_true': '#00008B', 'color_pred': '#069AF3'}, 
    'evi': {'climits': [-0.15, 0.15], 'cint': 0.075, 'difference_climits': [-0.15, 0.15], 'color_true': '#054907', 'color_pred': '#15B01A'}, ### FINE TUNE
    'ndvi': {'climits': [-0.3, 0.3], 'cint': 0.2, 'difference_climits': [-0.4, 0.4], 'color_true': '#054907', 'color_pred': '#15B01A'}, ### FINE TUNE
    'fpar': {'climits': [-0.3, 0.3], 'cint': 0.2, 'difference_climits': [-0.4, 0.4], 'color_true': '#054907', 'color_pred': '#15B01A'}, ### FINE TUNE
    'lai': {'climits': [-2.0, 2.0], 'cint': 1, 'difference_climits': [-3.0, 3.0], 'color_true': '#054907', 'color_pred': '#15B01A'}, ### FINE TUNE  
    'swvl1': {'climits': [-15, 15], 'cint': 5, 'difference_climits': [-10, 10], 'color_true': '#00008B', 'color_pred': '#069AF3'}, # Max color count, if used, is around 25
    'swvl2': {'climits': [-40, 40], 'cint': 15, 'difference_climits': [-45, 45], 'color_true': '#00008B', 'color_pred': '#069AF3'},
    'swvl3': {'climits': [-40, 40], 'cint': 5, 'difference_climits': [-45, 45], 'color_true': '#00008B', 'color_pred': '#069AF3'},
    'swvl4': {'climits': [-40, 40], 'cint': 5, 'difference_climits': [-45, 45], 'color_true': '#00008B', 'color_pred': '#069AF3'},
    'fdii1': {'climits': [-20, 20], 'cint': 10, 'difference_climits': [-20, 20]},
    'fdii2': {'climits': [-20, 20], 'cint': 10, 'difference_climits': [-20, 20]},
    'fdii3': {'climits': [-30, 30], 'cint': 10, 'difference_climits': [-30, 30]},
    'fdii4': {'climits': [-30, 30], 'cint': 10, 'difference_climits': [-30, 30]},
    'sesr': {'climits': [-3.0, 3.0], 'cint': 1, 'difference_climits': [-3.0, 3.0]} 
}


# Function to generate a plot of performance metrics with forecast hour
def plot_metric(
        metric, 
        lead_time, 
        metric_name, 
        var_name, 
        climatology = None, 
        persistence = None, 
        month = 6, 
        year = 2018, 
        add_variation = False, 
        variation = None,
        anom = False,
        additional_plots = None,
        additional_plot_labels = None,
        additional_plot_colors = None,
        path = './Figures/', 
        savename = 'timeseries.png'
        ) -> None:
    '''
    Create plot of a metric against forecast lead time. Plot style varies with parameters, 
    it can include climatology and persistence skill plots, a speggatti plot of multiple 
    forecasts skill scores, or shading of one standard deviation

    Input:
    :param metric: The metric to plot (np.ndarray). If shape is num_forecast_steps, plots metric. 
                   If shape is n_forecasts x num_forecast_steps, plots average of metric (bold) and 
                   speggatti plot for each forecast if add_variation = False, else plots average of
                   metric and adds shading for 1 standard deviation of metric.
    :param lead_time: Lead time of each forecast step (x axis of plot; np.ndarray of shape num_forecast_steps) 
    :param metric_name: Name of the metric being plotted
    :param var_name: Name variable being plotted. Must be a key in full_names and units
    :param climatology: Metric score for climatology forecasts (np.ndarray of shape num_forecast_steps); if None, climatology is not plotted
    :param persistence: Metric score for persistence forecasts (np.ndarray of shape num_forecast_steps); if None, persistence is not plotted
    :param month: Int; month the forecast was initialized on (used for title information)
    :param year: Int; year the forecast was initialized on (used for title information)
    :param add_variation: Boolean; Add shading indicating variation in metric skill (ndim of metric must be 2)
    :param variation: 2D Tuple giving lower and upper bounds of the plotted variation respectively. If None, defaults to 1 std dev of metric.
    :param anom: Boolean; Indicates whether the metric is for climate anomalies
    :param additional_plots: Tuple of additional lines to plot if desired
    :param additional_plot_labels: Tuple of legend labels for eachadditional plot
    :param additional_plot_colors: Tuple of line colors for each additional plot
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''
    
    # Obtain the full variable name
    if var_name in full_names.keys():
        variable = full_names[var_name]
    else:
        variable = 'Overall'

    if anom:
        variable = variable + ' Anomalies'

    # Determine the average of metric if necessary
    if len(metric.shape) > 1:
        metric_average = np.nanmean(metric, axis = 0)
    else:
        metric_average = metric

    # Determine the standard deviation of metric if necessary
    if add_variation & (variation is None):
        metric_std = np.nanstd(metric, axis = 0)

    # Initialize the figure
    fig, ax = plt.subplots(figsize = [12, 8])

    # Set the title
    if (month is None) & (year is None):
        # ax.set_title('Average %s Forecast Skill vs Forecast Length\nfor All Forecasts'%(variable), fontsize = 18)
        ax.set_title('%s'%(variable), fontsize = 18)
    elif (year is None) & ((month >= 3) & (month <= 8)):
        ax.set_title('%s'%(variable), fontsize = 18)
        # ax.set_title('Average %s Forecast Skill vs Forecast Length\nfor All Spring and Summer Forecasts'%(variable), fontsize = 18)
    elif (year is None) & ((month >= 9) | (month <= 2)):
        ax.set_title('%s'%(variable), fontsize = 18)
        # ax.set_title('Average %s Forecast Skill vs Forecast Length\nfor All Fall and Winter Forecasts'%(variable), fontsize = 18)
    else:
        ax.set_title('%s Forecast Skill vs Forecast Length\nfor Forecasts starting in %d, %d'%(variable, month, year), fontsize = 18)
    
    # Make a speggatti plot if specified
    if (len(metric.shape) > 1) & (add_variation == False):
        I, J = metric.shape

        # One line for each forecast
        for i in range(I):
            ax.plot(lead_time, metric[i,:], color = 'grey', linewidth = 0.5)

    # Plot average/metric values
    ax.plot(lead_time, metric_average, color = 'k', linewidth = 2.5, label = 'CrossFormer')

    # Add the shading for standard deviation if specified
    if add_variation:
        if variation is None:
            ax.fill_between(lead_time, metric_average, metric_average + metric_std, color = 'grey', alpha = 0.5)
            ax.fill_between(lead_time, metric_average, metric_average - metric_std, color = 'grey', alpha = 0.5)
        else:
            ax.fill_between(lead_time, metric_average, variation[1], color = 'grey', alpha = 0.5)
            ax.fill_between(lead_time, metric_average, variation[0], color = 'grey', alpha = 0.5)
            

    # Plot climatology if designated
    if climatology is not None:
        ax.plot(lead_time, np.nanmean(climatology, axis = 0), color = 'b', linewidth = 2.5, label = 'Climatology')
        # if add_variation:
            # ax.fill_between(y, np.nanmean(climatology, axis = 0), 
            #                 np.nanmean(climatology, axis = 0) + np.nanstd(climatology, axis = 0), 
            #                 color = 'g', alpha = 0.5)
            # ax.fill_between(y, np.nanmean(climatology, axis = 0), 
            #                 np.nanmean(climatology, axis = 0) - np.nanstd(climatology, axis = 0), 
            #                 color = 'g', alpha = 0.5)

    # Plot persistence if designated
    if persistence is not None:
        ax.plot(lead_time, np.nanmean(persistence, axis = 0), color = 'r', linewidth = 2.5, label = 'Persistence')
        # if add_variation:
        #     ax.fill_between(y, np.nanmean(persistence, axis = 0), 
        #                     np.nanmean(persistence, axis = 0) + np.nanstd(persistence, axis = 0), 
        #                     color = 'b', alpha = 0.5)
        #     ax.fill_between(y, np.nanmean(persistence, axis = 0), 
        #                     np.nanmean(persistence, axis = 0) - np.nanstd(persistence, axis = 0), 
        #                     color = 'b', alpha = 0.5)

    if additional_plots is not None:
        if (additional_plot_labels is None) | (additional_plot_colors is None):
            print("additional_plot_labels and additional_plot_colors must be provided to make additional plots")

        elif (len(additional_plot_labels) != len(additional_plots)) | (len(additional_plot_labels) != len(additional_plots)):
            print("additional_plot_labels and additional_plot_colors must be the same length as additional_plots")
        
        else:
            for n, line in enumerate(additional_plots):
                ax.plot(lead_time, line, color = additional_plot_colors[n], linewidth = 2.5, label = additional_plot_labels[n])

    # Add a legend if climatology and/or persistence was plotted
    if (climatology is not None) | (persistence is not None) | (additional_plots is not None):
        ax.legend(fontsize = 18)
        
    # Add labels
    if (metric_name.upper() == 'ACC') | (metric_name.upper() == 'RPC'):
        ax.set_ylabel(metric_name.upper(), fontsize = 18)
    else:
        ax.set_ylabel('%s [%s]'%(metric_name.upper(), units[var_name]), fontsize = 18)
    ax.set_xlabel('Lead Time [Days]', fontsize = 18)
    # ax.set_xlabel('Forecast Day', fontsize = 18)

    # Set the tick size
    for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
        i.set_size(18)

    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)


def plot_violin(
        true, 
        pred, 
        var_name, 
        path: str = './Figures/', 
        savename: str = 'violin.png'
        ) -> None:
    '''
    Create a violin plot at different lead times with true and predicted labels on different sides of each violin

    Inputs:
    :param true: True labels on the left hand side of each violin (np.ndarray with shape time)
    :param pred: Predicted labels on the right hand side of each violin (np.array with shape time x num_forecast_steps)
    :param var_name: Name variable being plotted. Must be a key in full_names, units, and anomaly_plotting_information
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''

    # Collect the full variable name
    if var_name in full_names.keys():
        variable = full_names[var_name]
    else:
        variable = 'Overall'

    # Set up lists to plot multiple violins, one for each forecast step plotted
    true_dataset = [true, true, true, true]
    pred_dataset = [pred[:,0], pred[:,29], pred[:,59], pred[:,89]]

    # Initialize the figure
    fig, ax = plt.subplots(figsize = [12, 8])

    # Set the title
    ax.set_title('%s Anomalies [%s]'%(variable, units[var_name]), fontsize = 18)

    # Make the violin plot
    true_pcs = ax.violinplot(true_dataset, showmeans = True, showextrema = True, side = 'low')#, label = 'True Anomalies')
    pred_pcs = ax.violinplot(pred_dataset, showmeans = True, showextrema = True, side = 'high')#, label = 'Predicted Anomalies')

    # Set the color and alpha for the true labels in the violin plots
    for pc in true_pcs['bodies']:
        pc.set_facecolor(anomaly_plotting_information[var_name]['color_true'])
        pc.set_edgecolor(anomaly_plotting_information[var_name]['color_true'])
        pc.set_alpha(0.6)
        
    # Set the color and alpha for the predicted labels in the violin plots
    for pc in pred_pcs['bodies']:
        pc.set_facecolor(anomaly_plotting_information[var_name]['color_pred'])
        pc.set_edgecolor(anomaly_plotting_information[var_name]['color_pred'])
        pc.set_alpha(0.6)

    # Set the line style and size for the means in violins
    true_pcs['cmeans'].set_color(anomaly_plotting_information[var_name]['color_true'])
    true_pcs['cmeans'].set_linestyle('--')
    true_pcs['cmeans'].set_linewidth(3)

    pred_pcs['cmeans'].set_color(anomaly_plotting_information[var_name]['color_pred'])
    pred_pcs['cmeans'].set_linestyle('--')
    pred_pcs['cmeans'].set_linewidth(3)

    # Set the line style and size for the extrema (max and min) in the violins, and in the central stem of the violins
    true_pcs['cmaxes'].set_color(anomaly_plotting_information[var_name]['color_true'])
    true_pcs['cmins'].set_color(anomaly_plotting_information[var_name]['color_true'])
    true_pcs['cbars'].set_color(anomaly_plotting_information[var_name]['color_true'])
    true_pcs['cmaxes'].set_linewidth(3)
    true_pcs['cmins'].set_linewidth(3)

    pred_pcs['cmaxes'].set_color(anomaly_plotting_information[var_name]['color_pred'])
    pred_pcs['cmins'].set_color(anomaly_plotting_information[var_name]['color_pred'])
    pred_pcs['cbars'].set_color(anomaly_plotting_information[var_name]['color_pred'])
    pred_pcs['cmaxes'].set_linewidth(3)
    pred_pcs['cmins'].set_linewidth(3)

    # Make the legend
    labels = []

    # Make color patches (one for true and one for predicted labels) for the legend
    true_color_patch = mpatches.Patch(color = true_pcs['bodies'][0].get_facecolor().flatten())
    pred_color_patch = mpatches.Patch(color = pred_pcs['bodies'][0].get_facecolor().flatten())

    # Add labels for the color patches
    labels.append((true_color_patch, 'True Labels'))
    labels.append((pred_color_patch, 'CrossFormer'))

    # Make the legend for the color patches
    ax.legend(*zip(*labels), loc = 'upper left', fontsize = 18)

    # Add labels
    ax.set_ylabel('%s Anomalies [%s]'%(variable, units[var_name]), fontsize = 18)
    ax.set_xlabel('Lead Time [Days]', fontsize = 18)

    # Set the ticks for each violin
    fh = [1, 30, 60, 90]
    ax.set_xticks(np.arange(1, len(fh)+1))

    ax.set_xticklabels(fh)

    # Set the tick size
    for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
        i.set_size(18)

    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)


# Function to generate maps of true labels and predictions
def make_comparison_map(
        y, 
        y_pred, 
        climatology, 
        lat, 
        lon, 
        time, 
        var_name: str = 'tmp', 
        forecast_hour: int = 24, 
        path: str = './Figures/', 
        savename: str = 'timeseries.png'
        ) -> None:
    '''
    Create a set of maps for y, y_pred, the climatological average, and the difference between y and y_pred for the globe
    
    Inputs:
    :param y: True labels that will be plotted (np.ndarray of shape lat x lon)
    :param y_pred: Predicted labels that will be plotted (np.ndarray of shape lat x lon)
    :param climatology: The climatological average for each grid point (np.ndarray of shape lat x lon)
    :param lat: Latitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param time: Valid timestamp for maps being made
    :param var_name: Name variable being plotted. Must be a key in full_names, variables and units
    :param forecast_hour: Lead time (in hours) of the predictions (y_pred)
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''
    
    # Set colorbar information
    cname = color_information[var_name]['cname']
    cmin = color_information[var_name]['climits'][0]; cmax = color_information[var_name]['climits'][1]; cint = (cmax - cmin)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin, cmax + cint, cint)
    nlevs = len(clevs)
    cmap  = plt.get_cmap(name = cname, lut = nlevs)
    
    # Lonitude and latitude tick information
    lat_int = 30
    lon_int = 60
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.EckertIII()
    
    # Set the title information and labels for each plot
    title_information = full_names[var_name]
    if forecast_hour is None:
        # labels = ['True %s'%title_information, 'Climatology Prediction for %s'%title_information, '%s Prediction'%title_information]
        labels = ['True %s\nValid: %s'%(title_information, time.isoformat()), 'Climatology', '%s'%title_information]
    else:
        # labels = ['True %s'%title_information, 'Climatology Prediction for %s'%title_information, '%d Day %s Prediction'%(forecast_hour/24, title_information)]
        labels = ['True %s\nValid: %s'%(title_information, time.isoformat()), 'Climatology', '%d Day %s Prediction'%(forecast_hour/24, title_information)]

    # Initialize the figure
    fig, axes = plt.subplots(figsize = [12, 27], nrows = 4, ncols = 1, 
                             subplot_kw = {'projection': fig_proj})
    plt.subplots_adjust(hspace = 0.25)
    #plt.subplots_adjust(hspace = -0.4)

    # Loop over y, climatology and y_pred to make a map for each
    for n, data in enumerate([y, climatology, y_pred]):
        # Set the title
        axes[n].set_title('%s'%(labels[n]), size = 18)
        
        # Add ocean features
        axes[n].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)
        
        # Add coastlines and country borders
        axes[n].coastlines(edgecolor = 'black', zorder = 3)
        axes[n].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

        # Adjust the ticks

        # Gridlines for the EckertIII projection and tick information
        gl = axes[n].gridlines(xlocs = LonLabel, ylocs = LatLabel,
                               draw_labels = True,
                               x_inline = False, y_inline = False,
                               lw = 0.8, linestyle = '--', color = 'grey')

        # Adjust the tick size
        gl.xlabel_style = {'size': 16}
        gl.ylabel_style = {'size': 16}
        gl.rotate_labels = False

        # Plot the data
        cs = axes[n].pcolormesh(lon, lat, data, vmin = cmin, vmax = cmax,
                                  cmap = cmap, transform = data_proj, zorder = 1)


    # Set the colorbar extent based on variable
    if (var_name == 'ndvi') | (var_name == 'fpar') | (var_name == 'cvh') | (var_name == 'cvl'):
        extend = None
    elif ('tp' in var_name) | ('swvl' in var_name) | ('fdii' in var_name) | ('q_tot' in var_name) | (var_name == 'ws') | (var_name == 'fg10') | (var_name == 'ssr'):
        extend = 'max'
    else:
        extend = 'both'

    # Set the colorbar size and location
    cbax = fig.add_axes([0.965, 0.30, 0.020, 0.59])

    # Make the colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap, extend  = extend, orientation = 'vertical')

    # Set the colorbar label
    cbar.ax.set_ylabel('%s (%s)'%(variables[var_name], units[var_name]), fontsize = 26)

    # Set the colorbar tick size
    for i in cbar.ax.yaxis.get_ticklabels():
        i.set_size(26)
        
        
    # Make the true - pred plot
    # Color information for the difference plot
    cmin_new = anomaly_plotting_information[var_name]['difference_climits'][0]; cmax_new = anomaly_plotting_information[var_name]['difference_climits'][1]
    cint = (cmax_new - cmin_new)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin_new, cmax_new + cint, cint)
    nlevs = len(clevs)
    cmap_new = plt.get_cmap(name = 'coolwarm_r', lut = nlevs)

    # Set the difference title
    axes[3].set_title('True - Predicted Labels', size = 18)
    
    # Add ocean features
    axes[3].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

    # Add coastlines and country borders
    axes[3].coastlines(edgecolor = 'black', zorder = 3)
    axes[3].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

    # Adjust the ticks

    # Gridlines for the EckertIII projection and tick information
    gl = axes[3].gridlines(xlocs = LonLabel, ylocs = LatLabel,
                           draw_labels = True,
                           x_inline = False, y_inline = False,
                           lw = 0.8, linestyle = '--', color = 'grey')
    
    # Adjust the tick size
    gl.xlabel_style = {'size': 16}
    gl.ylabel_style = {'size': 16}
    gl.rotate_labels = False

    # Plot the data
    cs = axes[3].pcolormesh(lon, lat, y - y_pred, vmin = cmin_new, vmax = cmax_new,
                            cmap = cmap_new, transform = data_proj, zorder = 1)

    # Set the difference plot colorbar information
    cbax = fig.add_axes([0.965, 0.11, 0.020, 0.17])#[0.925, 0.235, 0.020, 0.21])

    # Make the difference plot colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap_new, extend = 'both', orientation = 'vertical')

    # Set the difference plot colorbar label
    cbar.ax.set_ylabel('Difference (%s)'%(units[var_name]), fontsize = 16)

    # Set the difference plot colorbar ticks
    cbar.ax.set_yticks(np.arange(cmin_new, cmax_new+0.00001, anomaly_plotting_information[var_name]['cint']))

    # Set the colorbar tick size
    for i in cbar.ax.yaxis.get_ticklabels():
        i.set_size(16)

    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)
    plt.close()


def make_anomaly_map(
        y, 
        y_pred, 
        lat, 
        lon, 
        time, 
        var_name: str = 'tmp', 
        forecast_hour: int = 24, 
        path: str = './Figures/', 
        savename: str = 'timeseries.png'
        ) -> None:
    '''
    Create a set of maps for y and y_pred anomalies, and the difference between y and y_pred anomalies for the globe
    
    Inputs:
    :param y: True labels that will be plotted (np.ndarray of shape lat x lon)
    :param y_pred: Predicted labels that will be plotted (np.ndarray of shape lat x lon)
    :param lat: Latitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param time: Valid timestamp for maps being made
    :param var_name: Name variable being plotted. Must be a key in full_names, variables and units
    :param forecast_hour: Lead time (in hours) of the predictions (y_pred)
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''
    
    # Set colorbar information
    cname = 'BrBG' #color_information[var_name]['cname']
    cmin = anomaly_plotting_information[var_name]['climits'][0]; cmax = anomaly_plotting_information[var_name]['climits'][1]; cint = (cmax - cmin)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin, cmax + cint, cint)
    nlevs = len(clevs)
    cmap  = plt.get_cmap(name = cname, lut = nlevs)
    
    # Lonitude and latitude tick information
    lat_int = 30
    lon_int = 60
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.EckertIII()
    
    # Set the title information and labels for each plot
    title_information = full_names[var_name]
    if forecast_hour is None:
        labels = ['True %s\nValid: %s'%(title_information, time.isoformat()), '%s Prediction'%title_information]
    else:
        labels = ['True %s\nValid: %s'%(title_information, time.isoformat()), '%d Day %s Prediction'%(forecast_hour/24, title_information)]

    # Initialize the figure
    fig, axes = plt.subplots(figsize = [12, 27], nrows = 3, ncols = 1, 
                             subplot_kw = {'projection': fig_proj})
    plt.subplots_adjust(hspace = -0.35)
    # plt.subplots_adjust(hspace = -0.4)

    # Loop over y and y_pred to make a map for each
    for n, data in enumerate([y, y_pred]):
        # Set the title
        axes[n].set_title('%s'%(labels[n]), size = 18)
        
        # Add ocean features
        axes[n].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)
        
        # Add coastlines and country borders
        axes[n].coastlines(edgecolor = 'black', zorder = 3)
        axes[n].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

        # Adjust the ticks

        # Gridlines for the EckertIII projection and tick information
        gl = axes[n].gridlines(xlocs = LonLabel, ylocs = LatLabel,
                               draw_labels = True,
                               x_inline = False, y_inline = False,
                               lw = 0.8, linestyle = '--', color = 'grey')
        
        # Adjust the tick size
        gl.xlabel_style = {'size': 16}
        gl.ylabel_style = {'size': 16}
        gl.rotate_labels = False

        # Plot the data
        cs = axes[n].pcolormesh(lon, lat, data, vmin = cmin, vmax = cmax,
                                cmap = cmap, transform = data_proj, zorder = 1)

    # Set the colorbar size and location
    cbax = fig.add_axes([0.965, 0.40, 0.020, 0.40])

    # Make the colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap, extend = 'both', orientation = 'vertical')

    # Set the colorbar label
    cbar.ax.set_ylabel('%s Anomaly (%s)'%(variables[var_name], units[var_name]), fontsize = 18)

    # Set the colorbar tick size
    for i in cbar.ax.yaxis.get_ticklabels():
        i.set_size(16)    

    # Make the true - pred plot
    # Color information for the difference plot
    cmin_new = anomaly_plotting_information[var_name]['difference_climits'][0]; cmax_new = anomaly_plotting_information[var_name]['difference_climits'][1]
    cint = (cmax_new - cmin_new)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin_new, cmax_new + cint, cint)
    nlevs = len(clevs)
    cmap_new = plt.get_cmap(name = 'coolwarm_r', lut = nlevs)

    # Set the difference title
    axes[2].set_title('True - Predicted Anomalies', size = 18)
    
    # Add ocean features
    axes[2].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

    # Add coastlines and country borders
    axes[2].coastlines(edgecolor = 'black', zorder = 3)
    axes[2].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

    # Adjust the ticks

    # Gridlines for the EckertIII projection and tick information
    gl = axes[2].gridlines(xlocs = LonLabel, ylocs = LatLabel,
                           draw_labels = True,
                           x_inline = False, y_inline = False,
                           lw = 0.8, linestyle = '--', color = 'grey')
    
    # Adjust the tick size
    gl.xlabel_style = {'size': 16}
    gl.ylabel_style = {'size': 16}
    gl.rotate_labels = False

    # Plot the data
    cs = axes[2].pcolormesh(lon, lat, y - y_pred, vmin = cmin_new, vmax = cmax_new,
                              cmap = cmap_new, transform = data_proj, zorder = 1)


    # Set the difference plot colorbar information
    cbax = fig.add_axes([0.965, 0.19, 0.020, 0.18])#[0.925, 0.235, 0.020, 0.21])

    # Make the difference plot colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap_new, extend = 'both', orientation = 'vertical')

    # Set the difference plot colorbar label
    cbar.ax.set_ylabel('Difference (%s)'%(units[var_name]), fontsize = 16)

    # Set the difference plot colorbar ticks
    cbar.ax.set_yticks(np.arange(cmin_new, cmax_new+0.00001, anomaly_plotting_information[var_name]['cint']))

    # Set the colorbar tick size
    for i in cbar.ax.yaxis.get_ticklabels():
        i.set_size(16)

        
    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)
    plt.close()


def make_comparison_subset_map(
        y, 
        y_pred, 
        climatology, 
        lat, 
        lon, 
        time, 
        subset, 
        var_name: str = 'tmp', 
        forecast_hour: int = 24, 
        path: str = './Figures/', 
        savename: str = 'timeseries.png'
        ) -> None:
    '''
    Create a set of maps for y, y_pred, the climatological average, and the difference between y and y_pred for a subsetted region
    
    Inputs:
    :param y: True labels that will be plotted (np.ndarray of shape lat x lon)
    :param y_pred: Predicted labels that will be plotted (np.ndarray of shape lat x lon)
    :param climatology: The climatological average for each grid point (np.ndarray of shape lat x lon)
    :param lat: Latitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param time: Valid timestamp for maps being made
    :param subset: Name of the subset region being plotted over (must be a key in subset_information)
    :param var_name: Name variable being plotted. Must be a key in full_names, variables and units
    :param forecast_hour: Lead time (in hours) of the predictions (y_pred)
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''
    
    # Subset information
    lower_lat = subset_information[subset]['map_extent'][0]; upper_lat = subset_information[subset]['map_extent'][1]
    lower_lon = subset_information[subset]['map_extent'][2]; upper_lon = subset_information[subset]['map_extent'][3]

    # Set colorbar information
    cname = color_information[var_name]['cname']
    cmin = color_information[var_name]['climits'][0]; cmax = color_information[var_name]['climits'][1]; cint = (cmax - cmin)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin, cmax + cint, cint)
    nlevs = len(clevs)
    cmap  = plt.get_cmap(name = cname, lut = nlevs)
    
    # Lonitude and latitude tick information
    lat_int = 10
    lon_int = 20
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    LonFormatter = cticker.LongitudeFormatter()
    LatFormatter = cticker.LatitudeFormatter()
    empty_formatter = cticker.LatitudeFormatter(cardinal_labels = {'north': '', 'south': ''})
    
    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.PlateCarree()
    
    # Set the title information and labels for each plot
    title_information = full_names[var_name]
    if forecast_hour is None:
        labels = ['True %s'%title_information, 'Climatolgoy prediction', '%s Prediction'%title_information]
    else:
        labels = ['True %s'%title_information, 'Climatology prediction', '%d Day %s Prediction'%(forecast_hour/24, title_information)]

    # Initialize the figure
    fig, axes = plt.subplots(figsize = [18, 18], nrows = 1, ncols = 4, 
                             subplot_kw = {'projection': fig_proj})
    plt.subplots_adjust(wspace = subset_information[subset]['wspace'], hspace = subset_information[subset]['hspace'])

    # Loop over y, climatology and y_pred to make a map for each
    for n, data in enumerate([y, climatology, y_pred]):
        # Set the title
        axes[n].set_title('%s\nValid for %s'%(labels[n], time.isoformat()), size = 14)
        
        # Add ocean features
        axes[n].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

        # Add coastlines and country borders
        axes[n].coastlines(edgecolor = 'black', zorder = 3)
        axes[n].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

        # Adjust the ticks
        axes[n].set_xticks(LonLabel, crs = data_proj)
        axes[n].set_yticks(LatLabel, crs = data_proj)

        axes[n].set_xticklabels(LonLabel, fontsize = 14)

        axes[n].xaxis.set_major_formatter(LonFormatter)

        # Add y tick labels and formatting for the first plot
        if n == 0:
            axes[n].set_yticklabels(LatLabel, fontsize = 14)
            
            axes[n].yaxis.set_major_formatter(LatFormatter)
        else:
            axes[n].yaxis.set_major_formatter(empty_formatter)
            axes[n].set_yticklabels('', fontsize = 0)

        # Plot the data
        cs = axes[n].pcolormesh(lon, lat, data, vmin = cmin, vmax = cmax,
                                cmap = cmap, transform = data_proj, zorder = 1)

        # Set the map extent
        axes[n].set_extent([lower_lon, upper_lon, lower_lat, upper_lat])


    # Set the colorbar extent based on variable
    if (var_name == 'ndvi') | (var_name == 'fpar') | (var_name == 'cvh') | (var_name == 'cvl'):
        extend = None
    elif ('tp' in var_name) | ('swvl' in var_name) | ('fdii' in var_name) | ('q_tot' in var_name) | (var_name == 'ws') | (var_name == 'fg10') | (var_name == 'ssr'):
        extend = 'max'
    else:
        extend = 'both'

    # Set the colorbar size and location
    # cbax = fig.add_axes([0.925, 0.365, 0.020, 0.26]) # Settings for a single row
    cbax = fig.add_axes(subset_information[subset]['colorbar_coord'][0])#[0.925, 0.535, 0.020, 0.21])

    # Make the colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap, extend = extend, orientation = 'horizontal')

    # Make the colorbar label
    cbar.ax.set_xlabel('%s (%s)'%(variables[var_name], units[var_name]), fontsize = 14)

    # Set the colorbar tick size
    for i in cbar.ax.xaxis.get_ticklabels():
        i.set_size(14)
        

    # Make the true - pred plot
    # Color information for the difference plot
    cmin_new = anomaly_plotting_information[var_name]['difference_climits'][0]; cmax_new = anomaly_plotting_information[var_name]['difference_climits'][1]
    cint = (cmax_new - cmin_new)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin_new, cmax_new + cint, cint)
    nlevs = len(clevs)
    cmap_new = plt.get_cmap(name = 'coolwarm_r', lut = nlevs)

    # Set the difference title
    axes[3].set_title('True - Predicted Labels', size = 14)

    # Add ocean features
    axes[3].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

    # Add coastlines and country borders
    axes[3].coastlines(edgecolor = 'black', zorder = 3)
    axes[3].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

    # Adjust the ticks
    axes[3].set_xticks(LonLabel, crs = data_proj)
    axes[3].set_yticks(LatLabel, crs = data_proj)

    # axes[3].set_yticklabels(LatLabel, fontsize = 14)
    axes[3].set_xticklabels(LonLabel, fontsize = 14)

    axes[3].xaxis.set_major_formatter(LonFormatter)
    axes[3].yaxis.set_major_formatter(empty_formatter)
    axes[3].set_yticklabels('', fontsize = 0)

    # Plot the data
    cs = axes[3].pcolormesh(lon, lat, y - y_pred, vmin = cmin_new, vmax = cmax_new,
                              cmap = cmap_new, transform = data_proj, zorder = 1)

    # Set the map extent
    axes[3].set_extent([lower_lon, upper_lon, lower_lat, upper_lat])

    # Set the difference plot colorbar information
    cbax = fig.add_axes(subset_information[subset]['colorbar_coord'][1])#[0.925, 0.235, 0.020, 0.21])

    # Make the difference plot colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap_new, extend = 'both', orientation = 'horizontal')

    # Set the difference plot colorbar label
    cbar.ax.set_xlabel('Difference (%s)'%(units[var_name]), fontsize = 14)

    # Set the difference plot colorbar ticks
    cbar.ax.set_xticks(np.arange(cmin_new, cmax_new+0.00001, anomaly_plotting_information[var_name]['cint']))

    # Set the colorbar tick size
    for i in cbar.ax.xaxis.get_ticklabels():
        i.set_size(14)
    
        
    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)
    plt.close()


def make_anomaly_subset_map(
        y, 
        y_pred, 
        lat, 
        lon, 
        time, 
        subset, 
        var_name: str = 'tmp', 
        forecast_hour: int = 24, 
        path: str = './Figures/', 
        savename: str = 'timeseries.png'
        ) -> None:
    '''
    Create a set of maps for y and y_pred anomalies, and the difference between y and y_pred anomalies for a subsetted region
    
    Inputs:
    :param y: True labels that will be plotted (np.ndarray of shape lat x lon)
    :param y_pred: Predicted labels that will be plotted (np.ndarray of shape lat x lon)
    :param lat: Latitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param time: Valid timestamp for maps being made
    :param subset: Name of the subset region being plotted over (must be a key in subset_information)
    :param var_name: Name variable being plotted. Must be a key in full_names, variables and units
    :param forecast_hour: Lead time (in hours) of the predictions (y_pred)
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''

    # Subset information
    lower_lat = subset_information[subset]['map_extent'][0]; upper_lat = subset_information[subset]['map_extent'][1]
    lower_lon = subset_information[subset]['map_extent'][2]; upper_lon = subset_information[subset]['map_extent'][3]

    # Set colorbar information
    cname = 'BrBG' #color_information[var_name]['cname']
    cmin = anomaly_plotting_information[var_name]['climits'][0]; cmax = anomaly_plotting_information[var_name]['climits'][1]
    cint = (cmax - cmin)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin, cmax + cint, cint)
    nlevs = len(clevs)
    cmap  = plt.get_cmap(name = cname, lut = nlevs)
    
    # Lonitude and latitude tick information
    lat_int = 10
    lon_int = 20
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    LonFormatter = cticker.LongitudeFormatter()
    LatFormatter = cticker.LatitudeFormatter()
    empty_formatter = cticker.LatitudeFormatter(cardinal_labels = {'north': '', 'south': ''})
    
    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.PlateCarree()
    
    # Set the title information and labels for each plot
    title_information = full_names[var_name]
    if forecast_hour is None:
        labels = ['True %s'%title_information, '%s Prediction'%title_information]
    else:
        labels = ['True %s'%title_information, '%d Day %s Prediction'%(forecast_hour/24, title_information)]

    # Initialize the figure
    fig, axes = plt.subplots(figsize = [18, 18], nrows = 1, ncols = 3, 
                             subplot_kw = {'projection': fig_proj})
    plt.subplots_adjust(wspace = subset_information[subset]['wspace'], hspace = subset_information[subset]['hspace_anomaly'])

    # Loop over y and y_pred to make a map for each
    for n, data in enumerate([y, y_pred]):
        # Set the title
        axes[n].set_title('%s\nValid for %s'%(labels[n], time.isoformat()), size = 16)
        
        # Add ocean features
        axes[n].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

        # Add coastlines and country borders
        axes[n].coastlines(edgecolor = 'black', zorder = 3)
        axes[n].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

        # Adjust the ticks
        axes[n].set_xticks(LonLabel, crs = data_proj)
        axes[n].set_yticks(LatLabel, crs = data_proj)

        axes[n].set_xticklabels(LonLabel, fontsize = 14)

        axes[n].xaxis.set_major_formatter(LonFormatter)

        # Add y tick labels and formatting for the first plot
        if n == 0:
            axes[n].set_yticklabels(LatLabel, fontsize = 14)
            
            axes[n].yaxis.set_major_formatter(LatFormatter)
        else:
            axes[n].yaxis.set_major_formatter(empty_formatter)
            axes[n].set_yticklabels('', fontsize = 0)

        # Plot the data
        cs = axes[n].pcolormesh(lon, lat, data, vmin = cmin, vmax = cmax,
                                cmap = cmap, transform = data_proj, zorder = 1)

        # Set the map extent
        axes[n].set_extent([lower_lon, upper_lon, lower_lat, upper_lat])

    # Set the colorbar size and location
    # cbax = fig.add_axes([0.925, 0.365, 0.020, 0.26]) # Settings for a single row
    cbax = fig.add_axes(subset_information[subset]['colorbar_coord_anomaly'][0])#[0.925, 0.565, 0.020, 0.26])

    # Make the colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap, extend = 'both', orientation = 'horizontal')

    # Set the colorbar label
    cbar.ax.set_xlabel('%s Anomaly (%s)'%(variables[var_name], units[var_name]), fontsize = 16)

    # Set the colorbar tick size
    for i in cbar.ax.xaxis.get_ticklabels():
        i.set_size(16)
        
    # Make the true - pred plot
    # Color information for the difference plot
    cmin_new = anomaly_plotting_information[var_name]['difference_climits'][0]; cmax_new = anomaly_plotting_information[var_name]['difference_climits'][1]
    cint = (cmax_new - cmin_new)/20

    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs = np.arange(cmin_new, cmax_new + cint, cint)
    nlevs = len(clevs)
    cmap_new = plt.get_cmap(name = 'coolwarm_r', lut = nlevs)

    # Set the difference title
    axes[2].set_title('True - Predicted Anomalies', size = 16)

    # Add ocean features
    axes[2].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

    # Add coastlines and country borders
    axes[2].coastlines(edgecolor = 'black', zorder = 3)
    axes[2].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

    # Adjust the ticks
    axes[2].set_xticks(LonLabel, crs = data_proj)
    axes[2].set_yticks(LatLabel, crs = data_proj)

    # axes[2].set_yticklabels(LatLabel, fontsize = 14)
    axes[2].set_xticklabels(LonLabel, fontsize = 14)

    axes[2].xaxis.set_major_formatter(LonFormatter)
    axes[2].yaxis.set_major_formatter(empty_formatter)
    axes[2].set_yticklabels('', fontsize = 0)

    # Plot the data
    cs = axes[2].pcolormesh(lon, lat, y - y_pred, vmin = cmin_new, vmax = cmax_new,
                              cmap = cmap_new, transform = data_proj, zorder = 1)

    # Set the map extent
    axes[2].set_extent([lower_lon, upper_lon, lower_lat, upper_lat])

    # Set the difference plot colorbar information
    cbax = fig.add_axes(subset_information[subset]['colorbar_coord_anomaly'][1])#[0.925, 0.165, 0.020, 0.26])

    # Make the difference plot colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmap_new, extend = 'both', orientation = 'horizontal')

    # Set the difference plot colorbar label
    cbar.ax.set_xlabel('Difference (%s)'%(units[var_name]), fontsize = 16)

    # Set the difference plot colorbar ticks
    cbar.ax.set_xticks(np.arange(cmin_new, cmax_new+0.00001, anomaly_plotting_information[var_name]['cint']))

    # Set the colorbar ticks
    for i in cbar.ax.xaxis.get_ticklabels():
        i.set_size(16)

    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)
    plt.close()


def make_error_map(
        acc, 
        rmse, 
        lat, 
        lon,
        var_name: str = 'tmp',
        path: str = './Figures/', 
        savename: str = 'timeseries.png'
        ) -> None:
    '''
    Create a map of anomaly correlation coefficient (ACC) and root mean square error (RMSE) for the whole globe

    Inputs:
    :param acc: ACC to be plotted (np.ndarray with shape lat x lon)
    :param rmse: RMSE to be plotted (np.ndarray with shape lat x lon)
    :param lat: Latitudes labels for acc and rmse (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for acc and rmse (np.ndarray with shape lat x lon)
    :param var_name: Name variable the ACC and RMSE is for
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''
    
    # Set colorbar information
    cname = 'Reds'
    cmin_acc = 0.0; cmax_acc = 0.9; cint_acc = (cmax_acc - cmin_acc)/20
    cmin_rmse = color_information[var_name]['climits_metric'][0]; cmax_rmse = color_information[var_name]['climits_metric'][1]; cint_rmse = (cmax_rmse - cmin_rmse)/20

    # Colorbar intervals and colormap for acc
    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs_acc = np.arange(cmin_acc, cmax_acc + cint_acc, cint_acc)
    nlevs_acc = len(clevs_acc)
    cmap_acc  = plt.get_cmap(name = cname, lut = nlevs_acc)

    # Colorbar intervals and colormap for rmse
    clevs_rmse = np.arange(cmin_rmse, cmax_rmse + cint_rmse, cint_rmse)
    nlevs_rmse = len(clevs_rmse)
    cmap_rmse  = plt.get_cmap(name = cname, lut = nlevs_rmse)
    
    # Set color information in a list to loop over
    cmins = [cmin_acc, cmin_rmse]; cmaxs = [cmax_acc, cmax_rmse]; cmaps = [cmap_acc, cmap_rmse]
    extend = ['max', 'both']

    # Lonitude and latitude tick information
    lat_int = 30
    lon_int = 60
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.EckertIII()
    
    # Set the subtitle and colorbar labels, and the coordinates for each subplot
    title_information = full_names[var_name]
    labels = ['ACC for %s predictions'%title_information, 'RMSE for %s predictions'%title_information]
    color_labels = ['ACC', 'RMSE (%s)'%units[var_name]]
    vertical_coords = [0.55, 0.25]

    # Initialize the figure
    fig, axes = plt.subplots(figsize = [12, 18], nrows = 2, ncols = 1, 
                             subplot_kw = {'projection': fig_proj})
    plt.subplots_adjust(hspace = -0.4)

    # Loop over ACC and RMSE, creating a plot for each
    for n, data in enumerate([acc, rmse]):
        # Set the title
        # axes[n].set_title(labels[n], size = 18)
        axes[n].set_title(title_information, size = 18)
        
        # Add ocean features
        axes[n].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

        # Add coastlines and country borders
        axes[n].coastlines(edgecolor = 'black', zorder = 3)
        axes[n].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

        # Adjust the ticks
        
        # Gridlines for the EckertIII projection and tick information
        gl = axes[n].gridlines(xlocs = LonLabel, ylocs = LatLabel,
                                draw_labels = True,
                                x_inline = False, y_inline = False,
                                lw = 0.8, linestyle = '--', color = 'grey')
        
        # Adjust the tick size
        gl.xlabel_style = {'size': 16}
        gl.ylabel_style = {'size': 16}
        gl.rotate_labels = False

        # Plot the data
        cs = axes[n].pcolormesh(lon, lat, data, vmin = cmins[n], vmax = cmaxs[n],
                                cmap = cmaps[n], transform = data_proj, zorder = 1)

        # Set the extent over the landmasses of the world
        axes[n].set_extent([-179, 179, -65, 80])


        # Set the colorbar size and location
        cbax = fig.add_axes([0.965, vertical_coords[n], 0.020, 0.18])

        # Add the colorbar
        cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmaps[n], extend = extend[n], orientation = 'vertical')

        # Set the colorbar label
        cbar.ax.set_ylabel(color_labels[n], fontsize = 18)

        # Set the colorbar tick size
        for i in cbar.ax.yaxis.get_ticklabels():
            i.set_size(16)
        
    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)


def make_error_subset_map(
        acc, 
        rmse, 
        lat, 
        lon, 
        subset,
        var_name: str = 'tmp', 
        path: str = './Figures/', 
        savename: str = 'timeseries.png'
        ) -> None:
    '''
    Create a map of anomaly correlation coefficient (ACC) and root mean square error (RMSE) for a subsetted region

    Inputs:
    :param acc: ACC to be plotted (np.ndarray with shape lat x lon)
    :param rmse: RMSE to be plotted (np.ndarray with shape lat x lon)
    :param lat: Latitudes labels for acc and rmse (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for acc and rmse (np.ndarray with shape lat x lon)
    :param subset: Name of the subset region being plotted over (must be a key in subset_information)
    :param var_name: Name variable the ACC and RMSE is for
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''
    
    # Subset information
    lower_lat = subset_information[subset]['map_extent'][0]; upper_lat = subset_information[subset]['map_extent'][1]
    lower_lon = subset_information[subset]['map_extent'][2]; upper_lon = subset_information[subset]['map_extent'][3]

    # Colorbar information
    cname = 'Reds'
    cmin_acc = 0.0; cmax_acc = 0.9; cint_acc = (cmax_acc - cmin_acc)/20
    cmin_rmse = color_information[var_name]['climits_metric'][0]; cmax_rmse = color_information[var_name]['climits_metric'][1]; cint_rmse = (cmax_rmse - cmin_rmse)/20

    # Colorbar intervals and colormap for acc
    #cmin = 0; cmax = np.round(np.nanmax(np.stack([y, y_pred]))*1.10, 1); cint = (cmax - cmin)/20
    clevs_acc = np.arange(cmin_acc, cmax_acc + cint_acc, cint_acc)
    nlevs_acc = len(clevs_acc)
    cmap_acc  = plt.get_cmap(name = cname, lut = nlevs_acc)

    # Colorbar intervals and colormap for rmse
    clevs_rmse = np.arange(cmin_rmse, cmax_rmse + cint_rmse, cint_rmse)
    nlevs_rmse = len(clevs_rmse)
    cmap_rmse  = plt.get_cmap(name = cname, lut = nlevs_rmse)
    
    # Set color information in a list to loop over
    cmins = [cmin_acc, cmin_rmse]; cmaxs = [cmax_acc, cmax_rmse]; cmaps = [cmap_acc, cmap_rmse]
    extend = ['max', 'both']
    
    # Lonitude and latitude tick information
    lat_int = 10
    lon_int = 20
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    LonFormatter = cticker.LongitudeFormatter()
    LatFormatter = cticker.LatitudeFormatter()
    
    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.PlateCarree()
    
    # Collect the title information
    title_information = full_names[var_name]

    # Set the subtitle and colorbar labels, and the coordinates for each subplot
    labels = ['ACC for %s predictions'%title_information, 'RMSE for %s predictions'%title_information]
    color_labels = ['ACC', 'RMSE (%s)'%units[var_name]]
    horizontal_coords = [0.132, 0.55]

    # Initialize the figure
    fig, axes = plt.subplots(figsize = [12, 18], nrows = 1, ncols = 2, 
                             subplot_kw = {'projection': fig_proj})
    plt.subplots_adjust(wspace = subset_information[subset]['wspace_metric'])

    # Loop over ACC and RMSE, creating a plot for each
    for n, data in enumerate([acc, rmse]):
        # Set the title
        # axes[n].set_title(labels[n], size = 16)
        axes[n].set_title(title_information, size = 16)
        
        # Add ocean features
        axes[n].add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

        # Add coastlines and country borders
        axes[n].coastlines(edgecolor = 'black', zorder = 3)
        axes[n].add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

        # Set ticks
        axes[n].set_xticks(LonLabel, crs = data_proj)
        axes[n].set_yticks(LatLabel, crs = data_proj)

        # Set the tick labels
        axes[n].set_yticklabels(LatLabel, fontsize = 14)
        axes[n].set_xticklabels(LonLabel, fontsize = 14)

        # Format the ticks
        axes[n].xaxis.set_major_formatter(LonFormatter)
        axes[n].yaxis.set_major_formatter(LatFormatter)

        # Plot the data
        cs = axes[n].pcolormesh(lon, lat, data, vmin = cmins[n], vmax = cmaxs[n],
                                cmap = cmaps[n], transform = data_proj, zorder = 1)

        # Set the map extent to the subset region
        axes[n].set_extent([lower_lon, upper_lon, lower_lat, upper_lat])


        # Set the colorbar size and location
        cbax = fig.add_axes([horizontal_coords[n], 
                             subset_information[subset]['colorbar_coord_metric'][0],
                             subset_information[subset]['colorbar_coord_metric'][1],
                             subset_information[subset]['colorbar_coord_metric'][2]])#0.330, 0.34, 0.015])
        # Add the colorbar
        cbar = mcolorbar.Colorbar(cbax, mappable = cs, cmap = cmaps[n], extend = extend[n], orientation = 'horizontal')

        # Set the colorbar label
        cbar.ax.set_xlabel(color_labels[n], fontsize = 16)

        # Set the colorbar tick size
        for i in cbar.ax.xaxis.get_ticklabels():
            i.set_size(16)
        
    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)


# Histogram scatter plot
def make_histogram_scatter_plot(
        ytrue, 
        ypred, 
        variable, 
        forecast_day, 
        path: str = './Figures', 
        savename: str = 'tmp.png'
        ) -> None:
    '''
    Make a complex density scatter plot between ytrue and ypred with the corresponding histogram displayed on each axis

    Inputs:
    :param ytrue: True labels on the y-axis
    :param ypred: Predicted labels on the x-axis
    :param variable: Name of the variable being plotted. Must be a key in full_variable_name and color_information
    :param forecast_day: Lead time (in days) of the predictions in ypred
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''

    # Find all NaN values
    valid_indices = np.invert(np.isnan(ytrue.flatten()) | np.isnan(ypred.flatten()))

    # Determine the full variable name
    full_variable_name = full_names[variable]

    # Colorbar information for the density plot
    cmin = 0; cmax = 30; cint = (cmax - cmin)/100
    clevs = np.arange(cmin, cmax + cint, cint)
    nlevs = len(clevs)
    cmap  = plt.get_cmap(name = 'viridis', lut = nlevs)

    # Collect histogram information for the given variable
    max_value = color_information[variable]['hist_values'][1]
    min_value = color_information[variable]['hist_values'][0]
    max_counts = color_information[variable]['max_counts']

    # Certain variables should have minimums at 0
    if ('swvl' in variable) | ('fdii' in variable) | ('ws' in variable) | ('fg10' in variable) | ('tp' in variable):
        min_value = 0

    # Make a least squares regression line between ytrue and ypred
    slope, intercept = least_squares(ypred.flatten()[valid_indices], ytrue.flatten()[valid_indices])
    xhat = np.linspace(min_value, max_value, 100)
    yhat = slope * xhat + intercept

    # Intialize the figure as a 2 x 2 plot with 4:1 ratios (emphasizing the density plot)
    fig, ax = plt.subplot_mosaic([['hist_pred', '.'], ['hist2d', 'hist_true']], figsize = [12, 12],
                                  width_ratios = (4, 1), height_ratios = (1, 4))
    # fig, ax = plt.subplots(figsize = [12, 12])
    plt.subplots_adjust(hspace = 0.05, wspace = 0.05)

    # Set the title
    fig.suptitle('2D Histogram for %s\nfor a %02d day forecast'%(full_variable_name, forecast_day), y = 0.93, fontsize = 18)

    # Make the histogram of the predicted labels
    ax['hist_pred'].hist(ypred.flatten()[valid_indices], bins = 100, color = cmap(0.25))
    # Set the tick information
    ax['hist_pred'].tick_params(axis = 'x', labelbottom = False)
    # Set the x and y limits
    ax['hist_pred'].set_ylim([0, max_counts])
    ax['hist_pred'].set_xlim([min_value, max_value])
    # Set the size of the tick labels
    for i in ax['hist_pred'].yaxis.get_ticklabels():
        i.set_size(18)

    # Make the histogram of the true labels
    ax['hist_true'].hist(ytrue.flatten()[valid_indices], bins = 100, color = cmap(0.25), orientation = 'horizontal')
    # Set the tick information
    ax['hist_true'].tick_params(axis = 'y', labelleft= False)
    ax['hist_true'].tick_params(axis = 'x', labelrotation = 270)
    # Set the x and y limits
    ax['hist_true'].set_xlim([0, max_counts])
    ax['hist_true'].set_ylim([min_value, max_value])
    # Set the size of the tick labels
    for i in ax['hist_true'].xaxis.get_ticklabels():
        i.set_size(18)
    
    # Make the density plot
    h2d = ax['hist2d'].hist2d(ypred.flatten()[valid_indices], ytrue.flatten()[valid_indices], bins = 100, 
                              cmin = cmin+0.001, cmax = None, 
                              norm = mcolors.Normalize(vmin=cmin+1e-5, vmax = cmax, clip = True), cmap = cmap)
    # print(np.nanmin(h2d[0]), np.nanmax([h2d[0]]), np.nanmean(h2d[0]))

    # Plot the ideal regression line (slope = 1, bias = 0)
    ax['hist2d'].plot([min_value, max_value], [min_value, max_value], color = 'r', linewidth = 2.5, linestyle = '-')
    # Plot the linear regression line with slope and bias labeled
    ax['hist2d'].plot(xhat, yhat, color = 'k', linestyle = '-', linewidth = 2.5, label = 'y = %4.2fx + %4.2f'%(slope, intercept))

    # Add the regression line information to the plot
    ax['hist2d'].legend(loc = 'upper left', fontsize = 18)

    # Add labels
    ax['hist2d'].set_xlabel('Predicted Labels (%s)'%units[variable], fontsize = 18)
    ax['hist2d'].set_ylabel('True labels (%s)'%units[variable], fontsize = 18)

    # Set x and y limits
    ax['hist2d'].set_xlim([min_value, max_value])
    ax['hist2d'].set_ylim([min_value, max_value])

    # Set tick size
    for i in ax['hist2d'].xaxis.get_ticklabels() + ax['hist2d'].yaxis.get_ticklabels():
        i.set_size(18)

    # Add a colorbar
    # cbax = fig.add_axes([0.91, 0.11, 0.018, 0.77]) # for vertical orientation
    cbax = fig.add_axes([0.13, 0.03, 0.60, 0.018]) # for horizontal orientation
    # Add the colorbar
    cbar = mcolorbar.Colorbar(cbax, mappable = h2d[3], orientation = 'horizontal')

    # Add a colorbar label
    cbar.ax.set_xlabel('Counts', fontsize = 16)

    # Set the colorbar tick size
    for i in cbar.ax.xaxis.get_ticklabels():
        i.set_size(18)
    #cb = fig.colorbar(h2d, ax = ax, label = 'Counts')

    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)


def make_histogram(
        metric, 
        variable, 
        metric_name, 
        path: str = './Figures/', 
        savename: str = 'timeseries.png'
        ) -> None:
    '''
    Make a line histogram plot

    Inputs:
    :param metric: The data being plotted
    :param variable: Name of the variable being plotted, must be a key in full_variable_name
    :param metric_name: Name of the metric being plotted
    :param path: Directory path to where the plot will be saved
    :param savename: Filename of the figure when saved
    '''

    # Collect the full name of the variable
    full_variable_name = full_names[variable]

    # Remove NaN values
    valid_indices = np.invert(np.isnan(metric.flatten()))
    plot_metric = metric.flatten()[valid_indices]

    # Initialize the figure
    fig, ax = plt.subplots(figsize = [12, 8])

    # Set the title
    # ax.set_title('Distribution of %s for %s'%(metric_name.upper(), full_variable_name), fontsize = 18)
    ax.set_title('%s'%(full_variable_name), fontsize = 18)
    
    # Make the plot; # Note the * 100 in weights turns it from a fraction of the whole to a percentage
    bins = ax.hist(plot_metric, bins = 80, weights = 100 * np.ones((plot_metric.size))/plot_metric.size, 
                   histtype = 'step', log = True, color = 'black', linewidth = 1.0)

        
    # Add labels
    ax.set_ylabel('Fraction of pixels at error (%)', fontsize = 18)
    ax.set_xlabel('%s (%s)'%(metric_name.upper(), units[variable]), fontsize = 18)

    # Tick information
    for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
        i.set_size(18)

    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)


def make_metric_error_plots(
        ytrue, 
        files, 
        time, 
        lat, 
        lon, 
        sname, 
        plot_sname, 
        subset, 
        variable, 
        apply_mask, 
        data_path, 
        figure_path
        ) -> None:
    '''
    Create a set of error plots for a case study/set of predictions
    Plots include a map of the time averaged RMSE and ACC in space, and a histogram of RMSE

    Inputs:
    :param ytrue: Array of true labels (np.ndarray with shape time x lat x lon)
    :param files: List of filenames pointing to .nc files with predictions
    :param time: List time labels for each timestep in ytrue
    :param lat: Gridded latitude labels for making the maps (np.ndarray with shape lat x lon)
    :param lon: Gridded longitude labels for making the maps (np.ndarray with shape lat x lon)
    :param sname: Short name of the variable being plotted (i.e., the variable name in the .nc files)
    :param plot_sname: The short name of the variable, used for plotting. Must be a key in variables, full_names, etc.
    :param subset: Name of the subset the data is plotted over
    :param variable: Full name of the variable being plotted (used for making filenames for figures and checking upper air variables)
    :param apply_mask: Boolean indicating whether to apply land-sea and aridity masks before calculating RMSE and ACC
    :param data_path: Directory path pointing to directory with latitude weights and masks
    :param figure_path: Directory path pointing to where figures will be saved
    '''

    from metric_calculations import load_lat_weights
    from utils import subset_data

    # Turn the time labels into an array of datetimes
    time = np.array([t.to_pydatetime() for t in time])

    y_pred = []
    time_pred = []

    # Load the latitude weights
    latitude_weights, _, _ = load_lat_weights(
        filename = "lat_and_lons.nc",
        path = data_path,
        subset = None,
    )

    # Load in the predictions
    for file in new_sort(files):
        with Dataset(file, 'r') as nc:
            # Date labels for the predictions
            time_pred_tmp = nc.variables['time'][:]
            time_pred.append(datetime(1900,1,1) + timedelta(hours = time_pred_tmp.item()))
            
            # Load the predicted variable
            if ('200 mb' in variable) | ('200_mb' in variable):
                y_pred.append(nc.variables[sname][0,0,:,:])
            elif ('500 mb' in variable) | ('500_mb' in variable):
                y_pred.append(nc.variables[sname][0,1,:,:])
            else:
                y_pred.append(nc.variables[sname][0,:,:])

    y_pred = np.array(y_pred)
    
    # Focus on the prediction times
    time_ind = np.where( (time >= time_pred[0]) & (time <= time_pred[-1]) )[0]
    ytrue = ytrue[time_ind,:,:]

    # Calculate the error metrics
    acc = calculate_acc_in_space(y_pred, ytrue, latitude_weights = latitude_weights)
    rmse = calculate_rmse_in_space(y_pred, ytrue, latitude_weights = latitude_weights)


    # Make the plots
    if subset is not None:
        # Make the RMSE and ACC plots in space
        make_error_subset_map(acc, rmse, lat, lon, subset,
                              var_name = plot_sname,
                              path = figure_path, savename = '%s_%s_error_map.png'%(subset, variable))
        
        # Apply aridity and land-sea masks
        if apply_mask:
            # with Dataset('%s/aridity_mask.nc'%data_path, 'r') as nc:
            with Dataset('%s/aridity_mask_reduced.nc'%data_path, 'r') as nc:
                # ai_mask = nc.variables['aim'][:,:-1,:] # Note the aridity mask also masks out the oceans
                ai_mask = nc.variables['aim'][:]
            
            # with Dataset('%s/land.nc'%data_path, 'r') as nc:
            with Dataset('%s/land_reduced.nc'%data_path, 'r') as nc:
                # lsm_mask = nc.variables['lsm'][:,:-1,:] # Includes other sea points not in the aridity mask (e.g., Great Lakes)
                lsm_mask = nc.variables['lsm'][:]

            # Apply the masks
            acc = np.where(ai_mask == 1, acc, np.nan)
            acc = np.where(lsm_mask == 1, acc, np.nan)

            rmse = np.where(ai_mask == 1, rmse, np.nan)
            rmse = np.where(lsm_mask == 1, rmse, np.nan)

        if subset is not None:
            acc, _ ,_ = subset_data(acc, lat, lon, subset = subset)
            rmse, _, _ = subset_data(rmse, lat, lon, subset = subset)
            
        # Make the RMSE histogram plot
        make_histogram(rmse, plot_sname, 'rmse', path = figure_path, savename = '%s_%s_rmse_histogram.png'%(subset, variable))


def make_physical_comparison_plot():
    '''
    Placeholder for plots that compare a calculation on true labels with the same calculation on predicted labels.

    The function returns immediately and does not draw a figure.

    Outputs:
    :param result: None.
    '''
    return


def running_sum(
        data, 
        N: int = 7
        ) -> np.ndarray:
    '''
    Calculate an N day (end point) running sum 

    Inputs: 
    :param data: The dataset used to make the running sum (1D np.ndarray)
    :param N: Length of the running sum

    Outputs:
    :param run_sum: The running summation of data
    '''
    # data = data.astype(np.float64) # Change data to float64 to prevent precision errors in the center of data

    # Collect information on the dataset
    T= data.size
    data_copy = data.copy()

    # Peform the running summation using convolution
    run_sum = np.zeros((T, ))
    run_sum = np.convolve(data_copy, np.ones((N,)))[(N-1):]

    # print(N, run_sum)
    return run_sum


def calculate_percentiles(
        data, 
        timeseries, 
        times, 
        Nmax, 
        months, 
        days
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    '''
    Calculate a sequence (max, 98th, 95th, 90th, 80th, 70th, 50th, 30th, 20th, 10th, 5th, 2nd, min) 
    of percentiles for a time series

    Inputs:
    :param data: Input time series (a subset of timeseries) to accumulate
    :param timeseries: Timeseries to make statistics of
    :param times: Datetime labels for each time step in timeseries
    :param Nmax: Maximum number of days to perform accumulations
    :param months: Month labels for each time step in the full time series
    :param days: Day labels for each time step in the full time series

    Outputs:
    :param data: The original dataset with accumulated levels at each time step
    :param percentiles_100: The maximum of timeseries at different accumulation levels
    :param percentiles_98: 98th percentile of timeseries at different accumulation levels
    :param percentiles_95: 95th percentile of timeseries at different accumulation levels
    :param percentiles_90: 90th percentile of timeseries at different accumulation levels
    :param percentiles_80: 80th percentile of timeseries at different accumulation levels
    :param percentiles_70: 70th percentile of timeseries at different accumulation levels
    :param percentiles_50: The median of timeseries at different accumulation levels
    :param percentiles_30: 30th percentile of timeseries at different accumulation levels
    :param percentiles_20: 20th percentile of timeseries at different accumulation levels
    :param percentiles_10: 10th percentile of timeseries at different accumulation levels
    :param percentiles_5: 5th percentile of timeseries at different accumulation levels
    :param percentiles_2: 2nd percentile of timeseries at different accumulation levels
    :param percentiles_0: The minimum of timeseries at different accumulation levels
    '''

    # Initialize percentiles
    percentiles_100 = []
    percentiles_98 = []
    percentiles_95 = []
    percentiles_90 = []
    percentiles_80 = []
    percentiles_70 = []
    percentiles_50 = []
    percentiles_30 = []
    percentiles_20 = []
    percentiles_10 = []
    percentiles_5 = []
    percentiles_2 = []
    percentiles_0 = []

    # Convert the time series to float64 to avoid rounding and precision errors that cause unstable summations
    timeseries = timeseries.astype(np.float64)
    data = data.astype(np.float64)

    # Loop backwards through time, summing each point in the data 
    # and calculate statistics relative to the N-day accumulation and day of year
    n = 1
    for t in range(times.size):
        # Get the indices for all times with the current date (up to t to avoid end of window errors)
        ind = np.where( (times[t].month == months[n-1:]) & (times[t].day == days[n-1:]) )[0]

        if t > (times.size - Nmax): # (ind_t[0]-1)):
            # Add to the data (N-day accumulation)
            data[t] = data[t] + data[t-1]

            # Conducte a running summation of N days for statistics
            tmp = running_sum(timeseries, n)

            n = n + 1
        else:
            tmp = timeseries

        if len(ind) >= 1:
            # Calculate the maximum, minimum, median, and percentiles for the current N-day accumulation and day of year
            percentiles_100.append(np.nanmax(tmp[ind]))
            percentiles_98.append(np.nanpercentile(tmp[ind], 98))
            percentiles_95.append(np.nanpercentile(tmp[ind], 95))
            percentiles_90.append(np.nanpercentile(tmp[ind], 90))
            percentiles_80.append(np.nanpercentile(tmp[ind], 80))
            percentiles_70.append(np.nanpercentile(tmp[ind], 70))
            percentiles_50.append(np.nanmedian(tmp[ind]))
            percentiles_30.append(np.nanpercentile(tmp[ind], 30))
            percentiles_20.append(np.nanpercentile(tmp[ind], 20))
            percentiles_10.append(np.nanpercentile(tmp[ind], 10))
            percentiles_5.append(np.nanpercentile(tmp[ind], 5))
            percentiles_2.append(np.nanpercentile(tmp[ind], 2))
            percentiles_0.append(np.nanmin(tmp[ind]))
        else:
            # For the last day (when ind is empty), set the last point to NaN (last entry is needed so they have the same length as time_plot)
            percentiles_100.append(np.nan)
            percentiles_98.append(np.nan)
            percentiles_95.append(np.nan)
            percentiles_90.append(np.nan)
            percentiles_80.append(np.nan)
            percentiles_70.append(np.nan)
            percentiles_50.append(np.nan)
            percentiles_30.append(np.nan)
            percentiles_20.append(np.nan)
            percentiles_10.append(np.nan)
            percentiles_5.append(np.nan)
            percentiles_2.append(np.nan)
            percentiles_0.append(np.nan)


    # Turn the statistics into arrays
    percentiles_100 = np.array(percentiles_100)
    percentiles_98 = np.array(percentiles_98)
    percentiles_95 = np.array(percentiles_95)
    percentiles_90 = np.array(percentiles_90)
    percentiles_80 = np.array(percentiles_80)
    percentiles_70 = np.array(percentiles_70)
    percentiles_50 = np.array(percentiles_50)
    percentiles_30 = np.array(percentiles_30)
    percentiles_20 = np.array(percentiles_20)
    percentiles_10 = np.array(percentiles_10)
    percentiles_5 = np.array(percentiles_5)
    percentiles_2 = np.array(percentiles_2)
    percentiles_0 = np.array(percentiles_0)

    return data, percentiles_100, percentiles_98, percentiles_95, percentiles_90, percentiles_80, percentiles_70, percentiles_50, percentiles_30, percentiles_20, percentiles_10, percentiles_5, percentiles_2, percentiles_0


def make_modified_fingerprint_plot(
        timeseries, 
        timeseries_prediction, 
        times, 
        start, 
        variable: str = 'precipitation', 
        region: str = 'east africa'
        ) -> None:
    '''
    Make a modified drought fingerprint plot
    (modified in the two plots are seasonal-to-subseason and short range, 
    the plot goes forward in time, and also plots a prediction of the time series)

    Inputs:
    :param timeseries: Timeseries of the variable to be plotted (np.ndarray with shape time)
    :param timeseries_prediction: Prediction of timeseries by some model to be plotted on the S2S panel (np.ndarray with shape time_S2S_scale)
    :param times: Datetime labels for each timestep in timeseries (np.ndarray with shape time)
    :param start: The start date of the data plotted fingerprint (datetime)
    :param variable: Name of the variable being plotted; must be a key in get_var_shortname
    :param region: Name of the spatial region the time series represents
    '''
    # Get the variable short name
    sname = get_var_shortname(variable)
    ndays = [90, 180]

    # Initialize some variables
    one_year = np.array([datetime(2000, 1, 1) + timedelta(days = t) for t in range(366)])

    months = np.array([date.month for date in times])
    days = np.array([date.day for date in times])

    # Create a set of the time series that only runs to the "start" point (start point serves as "1 day accumulation")
    ind_t = np.where(start == times)[0]
    times_plot = times[:ind_t[0]]
    data_plot = timeseries[:ind_t[0]]

    # Convert the time series to float64 to avoid rounding and precision errors that cause unstable summations
    timeseries = timeseries.astype(np.float64)
    timeseries_prediction = timeseries_prediction.astype(np.float64)

    # Calculate accumulations for the predictions
    prediction_plot = timeseries_prediction
    for t in range(prediction_plot.size):
        if t == 0: #(prediction_plot.size - 1):
            continue
        else:
            prediction_plot[t] = prediction_plot[t] + prediction_plot[t-1]

    # Information for colors
    colors = {
        'minimum': 'white', 'W0': '#00FFFF', 'W1': '#ADD8E6', 'W2': '#7BC8F6', 'W3': '#069AF3', 'W4': '#0000FF',
        'median': 'black',
        'D0': '#FFFF14', 'D1': '#FCD37F', 'D2': '#FFAA00', 'D3': '#E60000', 'D4': '#730000', 'maximum': 'white'
    }

    ncols = 2

    # Functions to convert between the primary and secondary x-axes
    def accum_days_to_datetimes(x, initial_day):
        '''
        Convert an accumulated-day tick to a matplotlib date number.

        Inputs:
        :param x: Accumulated-day position on the secondary axis.
        :param initial_day: Datetime used as the origin of that axis.

        Outputs:
        :param date_num: Matplotlib date number for x.
        '''
        return -1*(x + mdates.date2num(initial_day))
        # return mdates.num2date(mdates.date2num(start) - x)
    
    def datetimes_to_accum_days(y, initial_day):
        '''
        Convert a matplotlib date number to an accumulated-day tick.

        Inputs:
        :param y: Matplotlib date number.
        :param initial_day: Datetime used as the origin of the accumulated-day axis.

        Outputs:
        :param accum_days: Accumulated-day position for y.
        '''
        return -1*(y - mdates.date2num(initial_day))
        # return mdates.date2num(start) - mdates.date2num(x)

    # Create the plot
    fig, ax = plt.subplots(figsize = [15, 10], ncols = ncols)

    # Initialize some information
    titles = ['S2S Range', 'Short Range']

    # S2S x-tick information
    ticks_short = []# datetime(start.year, (start.month - m)%12, 15) for m in range(int(times_plot.size/30))] # Make ticks for short range; one tick per month
    for m in range(int(times_plot.size/30)):
        if (start.month - m) <= 0:
            ticks_short.append(datetime(start.year, ((start.month - m)%12) + 1, 15))
        else:
            ticks_short.append(datetime(start.year, start.month - m, 15))
    
    # Secondary tick information (will have numbered labels)
    secondary_ticks = [np.arange(ndays[0]+1)[::30], np.arange(ndays[1]+1)[::30]] 

    # Set the title
    fig.suptitle('Accumulated %s ending %s for %s'%(variable, start.strftime('%Y-%m-%d'), region.title()), y = 0.95, fontsize = 18)

    for m in range(ncols):
        # Set short and long range titles
        ax[m].set_title(titles[m], fontsize = 18)

        # Calculate accumulation and percentiles
        (data, 
         percentiles_100, 
         percentiles_98, 
         percentiles_95, 
         percentiles_90, 
         percentiles_80, 
         percentiles_70, 
         percentiles_50, 
         percentiles_30, 
         percentiles_20,
         percentiles_10, 
         percentiles_5, 
         percentiles_2, 
         percentiles_0) = calculate_percentiles(data_plot.copy(), timeseries, times_plot, ndays[m], months, days)

        # Plot the statistics
        ax[m].plot(times_plot, percentiles_100, color = 'white', label = 'maximum')
        ax[m].fill_between(times_plot, percentiles_98, np.nanmax(percentiles_100), color = colors['W4'], alpha = 0.9, label = 'W4')
        ax[m].fill_between(times_plot, percentiles_95, percentiles_98, color = colors['W3'], alpha = 0.9, label = 'W3')
        ax[m].fill_between(times_plot, percentiles_90, percentiles_95, color = colors['W2'], alpha = 0.9, label = 'W2')
        ax[m].fill_between(times_plot, percentiles_80, percentiles_90, color = colors['W1'], alpha = 0.9, label = 'W1')
        ax[m].fill_between(times_plot, percentiles_70, percentiles_80, color = colors['W0'], alpha = 0.9, label = 'W0')
        ax[m].plot(times_plot, percentiles_50, color = 'black', label = 'median')
        ax[m].fill_between(times_plot, percentiles_20, percentiles_30, color = colors['D0'], alpha = 0.9, label = 'D0')
        ax[m].fill_between(times_plot, percentiles_10, percentiles_20, color = colors['D1'], alpha = 0.9, label = 'D1')
        ax[m].fill_between(times_plot, percentiles_5, percentiles_10, color = colors['D2'], alpha = 0.9, label = 'D2')
        ax[m].fill_between(times_plot, percentiles_2, percentiles_5, color = colors['D3'], alpha = 0.9, label = 'D3')
        ax[m].fill_between(times_plot, 0, percentiles_2, color = colors['D4'], alpha = 0.9, label = 'D4')
        ax[m].plot(times_plot, percentiles_0, color = 'white', label = 'minimum')

        # Plot the actual data
        ax[m].plot(times_plot, data, color = 'black', linewidth = 3.0, label = 'True Labels')

        # Plot the predictions of the variable for the S2S plot only (since predictions are only 90 days out)
        if 'S2S' in titles[m]:
            times_prediction = times_plot[-prediction_plot.size:]
            ax[m].plot(times_prediction, prediction_plot, color = 'black', linewidth = 3.0, linestyle = '--', label = 'CrossFormer')

        # Make a secondary axis to show days of accumulated variable
        sec_xaxis = ax[m].secondary_xaxis(location = -0.07, 
                                          functions = (partial(datetimes_to_accum_days, initial_day = start), 
                                                       partial(accum_days_to_datetimes, initial_day = start)))

        sec_xaxis.xaxis.set_ticks(secondary_ticks[m])#, labels = secondary_ticks[m].astype(str).tolist())

        #sec_xaxis.grid(True, axis = 'x', color = 'black', linewidth = 2, linestyle = ':')
        # A work around secondary_xaxis.grid() plotting nothing; manually make a line for each tick on the main axis
        for line in sec_xaxis.get_xticks():
            if (line == 0) | (line == ndays[m]):# | (line == ndays[1]):
                ls = '-'
            else:
                ls = ':'

            date = start - timedelta(days = line.astype(float))
            ax[m].axvline(date, color = 'k', linewidth = 2, linestyle = ls, zorder = 1)
        
        # Make the ticks large enough to connect the secondary axis to the graph
        sec_xaxis.tick_params(axis = 'x', direction = 'in', size = 40, width = 2)#, linestyle = '-')

        # Make the legend
        ax[m].legend(loc = 'upper left')

        # Set the x ticks
        ax[m].set_xticks(ticks_short)

        # Set x and y limits
        ax[m].set_xlim([start - timedelta(days = ndays[m]), start])
        ax[m].set_ylim([0, 1.05*np.nanmax(percentiles_100[-ndays[m]:])])

        ax[m].xaxis.set_major_formatter(DateFormatter('%b'))

        # Set x and y labels
        sec_xaxis.set_xlabel('Days of Accumulated %s'%variable, fontsize = 18)
        ax[m].set_ylabel('%s (%s)'%(variable.title(), units[sname]), fontsize = 18)

        # Set tick sizes
        for i in ax[m].xaxis.get_ticklabels() + ax[m].yaxis.get_ticklabels() + sec_xaxis.xaxis.get_ticklabels():
            i.set_size(18)

    # Save figure
    savename = 'fingerprint_plot_for_%s_%s.png'%(variable, region)
    plt.savefig('%s'%(savename), bbox_inches = 'tight')
    plt.show(block = False)


def make_fingerprint_plot(
        timeseries, 
        times, 
        start, 
        variable: str = 'precipitation', 
        region: str = 'east africa'
        ) -> None:
    '''
    Make the traditional drought fingerprint plot 
    (i.e., with a short range plot going 180 days back and a long range plot going to 5 years/1825 days, and going back in time)

    Inputs:
    :param timeseries: Timeseries of the variable to be plotted (np.ndarray with shape time)
    :param times: Datetime labels for each timestep in timeseries (np.ndarray with shape time)
    :param start: The start date of the data plotted fingerprint (datetime)
    :param variable: Name of the variable being plotted; must be a key in get_var_shortname
    :param region: Name of the spatial region the time series represents
    '''
    # Get the variable short name
    sname = get_var_shortname(variable)

    # Initialize some variables
    one_year = np.array([datetime(2000, 1, 1) + timedelta(days = t) for t in range(366)])

    months = np.array([date.month for date in times])
    days = np.array([date.day for date in times])

    # Create a set of the time series that only runs to the "start" point (start point serves as "1 day accumulation")
    ind_t = np.where(start == times)[0]
    times_plot = times[:ind_t[0]]
    data_plot = timeseries[:ind_t[0]]

    # Initialize percentiles lists
    percentiles_100 = []
    percentiles_98 = []
    percentiles_95 = []
    percentiles_90 = []
    percentiles_80 = []
    percentiles_70 = []
    percentiles_50 = []
    percentiles_30 = []
    percentiles_20 = []
    percentiles_10 = []
    percentiles_5 = []
    percentiles_2 = []
    percentiles_0 = []

    # Convert the time series to float64 to avoid rounding and precision errors that cause unstable summations
    timeseries = timeseries.astype(np.float64)

    # Loop backwards through time, summing each point in the data and calculation statistics relative to the N-day accumulation and day of year
    n = 1
    for t in reversed(range(times_plot.size)):
        # Get the indices for all times with the current date (up to t to avoid end of window errors)
        ind = np.where( (times_plot[t].month == months[:t]) & (times_plot[t].day == days[:t]) )[0]

        if np.invert(t == (ind_t[0]-1)):
            # Add to the data (N-day accumulation)
            data_plot[t] = data_plot[t] + data_plot[t+1]

            # Conduct a running summation of N days for statistics to compare data_plot to
            tmp = running_sum(timeseries, n)
        else:
            tmp = timeseries

        if len(ind) >= 1:
            # Calculate the maximum, minimum, median, and percentiles for the current N-day accumulation and day of year
            percentiles_100.append(np.nanmax(tmp[ind]))
            percentiles_98.append(np.nanpercentile(tmp[ind], 98))
            percentiles_95.append(np.nanpercentile(tmp[ind], 95))
            percentiles_90.append(np.nanpercentile(tmp[ind], 90))
            percentiles_80.append(np.nanpercentile(tmp[ind], 80))
            percentiles_70.append(np.nanpercentile(tmp[ind], 70))
            percentiles_50.append(np.nanmedian(tmp[ind]))
            percentiles_30.append(np.nanpercentile(tmp[ind], 30))
            percentiles_20.append(np.nanpercentile(tmp[ind], 20))
            percentiles_10.append(np.nanpercentile(tmp[ind], 10))
            percentiles_5.append(np.nanpercentile(tmp[ind], 5))
            percentiles_2.append(np.nanpercentile(tmp[ind], 2))
            percentiles_0.append(np.nanmin(tmp[ind]))
        else:
            # For the last day (when ind is empty), set the last point to NaN (last entry is needed so they have the same length as time_plot)
            percentiles_100.append(np.nan)
            percentiles_98.append(np.nan)
            percentiles_95.append(np.nan)
            percentiles_90.append(np.nan)
            percentiles_80.append(np.nan)
            percentiles_70.append(np.nan)
            percentiles_50.append(np.nan)
            percentiles_30.append(np.nan)
            percentiles_20.append(np.nan)
            percentiles_10.append(np.nan)
            percentiles_5.append(np.nan)
            percentiles_2.append(np.nan)
            percentiles_0.append(np.nan)

        n = n + 1

    # Turn the statistics into arrays and reverse them so they go forward in time 
    # Note the reversing step is not necessary, it just makes them consistent with data_plot and time_plot
    percentiles_100 = np.array(percentiles_100)[::-1]
    percentiles_98 = np.array(percentiles_98)[::-1]
    percentiles_95 = np.array(percentiles_95)[::-1]
    percentiles_90 = np.array(percentiles_90)[::-1]
    percentiles_80 = np.array(percentiles_80)[::-1]
    percentiles_70 = np.array(percentiles_70)[::-1]
    percentiles_50 = np.array(percentiles_50)[::-1]
    percentiles_30 = np.array(percentiles_30)[::-1]
    percentiles_20 = np.array(percentiles_20)[::-1]
    percentiles_10 = np.array(percentiles_10)[::-1]
    percentiles_5 = np.array(percentiles_5)[::-1]
    percentiles_2 = np.array(percentiles_2)[::-1]
    percentiles_0 = np.array(percentiles_0)[::-1]

    # Information for colors
    colors = {
        'minimum': 'white', 'W0': '#00FFFF', 'W1': '#ADD8E6', 'W2': '#7BC8F6', 'W3': '#069AF3', 'W4': '#0000FF',
        'median': 'black',
        'D0': '#FFFF14', 'D1': '#FCD37F', 'D2': '#FFAA00', 'D3': '#E60000', 'D4': '#730000', 'maximum': 'white'
    }

    ncols = 2

    # Functions to convert between the primary and secondary x-axes
    def accum_days_to_datetimes(x, initial_day):
        '''
        Convert an accumulated-day tick to a matplotlib date number.

        Inputs:
        :param x: Accumulated-day position on the secondary axis.
        :param initial_day: Datetime used as the origin of that axis.

        Outputs:
        :param date_num: Matplotlib date number for x.
        '''
        return -1*(x + mdates.date2num(initial_day))
        # return mdates.num2date(mdates.date2num(start) - x)
    
    def datetimes_to_accum_days(y, initial_day):
        '''
        Convert a matplotlib date number to an accumulated-day tick.

        Inputs:
        :param y: Matplotlib date number.
        :param initial_day: Datetime used as the origin of the accumulated-day axis.

        Outputs:
        :param accum_days: Accumulated-day position for y.
        '''
        return -1*(y - mdates.date2num(initial_day))
        # return mdates.date2num(start) - mdates.date2num(x)

    # Create the plot
    fig, ax = plt.subplots(figsize = [15, 10], ncols = ncols)

    # Initialize some information
    titles = ['Short Range', 'Long Range']
    ndays = [180, 1825]

    # Formattin information for the short range and long range plots
    formatters = [
        DateFormatter('%b'),
        DateFormatter('%Y')
    ]

    # Tick information for short range plot
    ticks_short = []# datetime(start.year, (start.month - m)%12, 15) for m in range(int(times_plot.size/30))] # Make ticks for short range; one tick per month
    for m in range(int(times_plot.size/30)):
        if (start.month - m) <= 0:
            ticks_short.append(datetime(start.year, ((start.month - m)%12) + 1, 15))
        else:
            ticks_short.append(datetime(start.year, start.month - m, 15))
            
    # Tick information for long range plot
    ticks_long = [datetime(start.year - m, 6, 1) for m in range(int(times_plot.size/365))] # Make ticks for long range; one tick per year 
    
    primary_ticks = [ticks_short, ticks_long] # Primary ticks (will have month name/year labels)
    secondary_ticks = [np.arange(ndays[0]+1)[::30], np.arange(ndays[1]+1)[::365]] # Ticks for secondary axis (will have numbered labels)

    # Set the title
    fig.suptitle('Accumulated %s ending %s for %s'%(variable, start.strftime('%Y-%m-%d'), region.title()), y = 0.95, fontsize = 18)

    for m in range(ncols):
        # Set short and long range titles
        ax[m].set_title(titles[m], fontsize = 18)
                
        # Plot the statistics
        ax[m].plot(times_plot[::-1], percentiles_100[::-1], color = 'white', label = 'maximum')
        ax[m].fill_between(times_plot[::-1], percentiles_98[::-1], np.nanmax(percentiles_100), color = colors['W4'], alpha = 0.9, label = 'W4')
        ax[m].fill_between(times_plot[::-1], percentiles_95[::-1], percentiles_98[::-1], color = colors['W3'], alpha = 0.9, label = 'W3')
        ax[m].fill_between(times_plot[::-1], percentiles_90[::-1], percentiles_95[::-1], color = colors['W2'], alpha = 0.9, label = 'W2')
        ax[m].fill_between(times_plot[::-1], percentiles_80[::-1], percentiles_90[::-1], color = colors['W1'], alpha = 0.9, label = 'W1')
        ax[m].fill_between(times_plot[::-1], percentiles_70[::-1], percentiles_80[::-1], color = colors['W0'], alpha = 0.9, label = 'W0')
        ax[m].plot(times_plot[::-1], percentiles_50[::-1], color = 'black', label = 'median')
        ax[m].fill_between(times_plot[::-1], percentiles_20[::-1], percentiles_30[::-1], color = colors['D0'], alpha = 0.9, label = 'D0')
        ax[m].fill_between(times_plot[::-1], percentiles_10[::-1], percentiles_20[::-1], color = colors['D1'], alpha = 0.9, label = 'D1')
        ax[m].fill_between(times_plot[::-1], percentiles_5[::-1], percentiles_10[::-1], color = colors['D2'], alpha = 0.9, label = 'D2')
        ax[m].fill_between(times_plot[::-1], percentiles_2[::-1], percentiles_5[::-1], color = colors['D3'], alpha = 0.9, label = 'D3')
        ax[m].fill_between(times_plot[::-1], 0, percentiles_2[::-1], color = colors['D4'], alpha = 0.9, label = 'D4')
        ax[m].plot(times_plot[::-1], percentiles_0[::-1], color = 'white', label = 'minimum')

        # Plot the actual data
        ax[m].plot(times_plot[::-1], data_plot[::-1], color = 'black', linewidth = 3.0, label = 'observations')

        # Make a secondary axis to show days of accumulated variable
        sec_xaxis = ax[m].secondary_xaxis(location = -0.07, 
                                          functions = (partial(datetimes_to_accum_days, initial_day = start), 
                                                       partial(accum_days_to_datetimes, initial_day = start)))

        sec_xaxis.xaxis.set_ticks(secondary_ticks[m])#, labels = secondary_ticks[m].astype(str).tolist())

        # A work around secondary_xaxis.grid() plotting nothing; manually make a line for each tick on the main axis
        for line in sec_xaxis.get_xticks():
            if (line == 0) | (line == ndays[0]) | (line == ndays[1]):
                ls = '-'
            else:
                ls = ':'

            date = start - timedelta(days = line.astype(float))
            ax[m].axvline(date, color = 'k', linewidth = 2, linestyle = ls, zorder = 1)
        
        # Make the ticks large enough to connect the secondary axis to the graph
        sec_xaxis.tick_params(axis = 'x', direction = 'in', size = 40, width = 2)#, linestyle = '-')

        # Make the legend
        ax[m].legend(loc = 'upper left')

        # Set the x ticks
        ax[m].set_xticks(primary_ticks[m])

        # Set x and y limits
        ax[m].set_xlim([start, start - timedelta(days = ndays[m])])
        ax[m].set_ylim([0, 1.05*np.nanmax(percentiles_100[-ndays[m]:])])

        ax[m].xaxis.set_major_formatter(formatters[m])

        # Set x and y labels
        sec_xaxis.set_xlabel('Days of Accumulated %s'%variable, fontsize = 18)
        ax[m].set_ylabel('%s (%s)'%(variable.title(), units[sname]), fontsize = 18)

        # Set tick sizes
        for i in ax[m].xaxis.get_ticklabels() + ax[m].yaxis.get_ticklabels() + sec_xaxis.xaxis.get_ticklabels():
            i.set_size(18)

    # Save figure
    savename = 'drought_fingerprint_plot_for_%s_%s.png'%(variable, region)
    plt.savefig('%s'%(savename), bbox_inches = 'tight')
    plt.show(block = False)


def make_score_cards(
        base_score, 
        prediction_score, 
        months, 
        variable: str = 'swvl1', 
        score: str = 'rmse', 
        subset: str = 'none',
        conf_interval = None,
        cmin: int = -15, 
        cmax: int = 15, 
        cint: float = 1.0, 
        path: str = './', 
        savename: str = 'tmp_scorecard.png'
    ) -> None:
    '''
    Create score cards of a metric for summer winter, and all months, and base scores plotted for reference.

    Inputs:
    :param base_score: The base scores the model skill will be compared against (np.array of shape time x lead time)
                       (i.e., score cards will show if prediction_score is better or worse than base_score)
    :param prediction_score: Skill score/metric of a set of model predictions (np.array of shape time x lead time)
    :param months: Month labels for every time step in base_score/prediction_score (np.array of shape time)
    :param variable: Short name of the various the score cards are being made for (must be a key in full_names and units)
    :param score: Name of the skill score/metric that is being plotted/compared in the score card
    :param subset: Name of the regional subset the metrics are for
    :param conf_interval: Optional pair of low and high interval arrays, each with shape time x lead time. None skips the interval file.
    :param cmin: The minimum value for the colorbar
    :param cmax: The maximum value for the colorbar
    :param cint: The interval between eavh number in the colorbar
    :param path: The path to the directory where the scorecard will be saved
    :param savename: The save/file name the scorecard will be saved as
    '''
    def quantify_change(true, pred, metric):
        '''
        Percent change of pred relative to true, signed so positive means an improvement.

        Inputs:
        :param true: Baseline score.
        :param pred: Prediction score.
        :param metric: Score name. acc keeps the sign; other scores flip it so that a decrease is positive.

        Outputs:
        :param percent_change: Signed percent change.
        '''
        percent_change = ((pred - true) / true) * 100

        # Change sign lower is better
        percent_change = percent_change if metric == 'acc' else -1 * percent_change

        return percent_change

    # Determin the regional label based on the subset
    if subset is None:
        label = 'Global'
    elif subset == 'sh':
        # label = 'Southern Hemisphere'
        label = 'SH'
    elif subset == 'nh':
        # label = 'Northern Hemisphere'
        label = 'NH'
    else:
        label = subset.title()
    
    Nrows = 4 # Number of rows in the table (Base prediction, all months, summer and winter months, fall and winter months)
    Nprediction_steps = 10 # Number of lead times to show
    y_labels = ['Climatology',
                label, 
                #'CrossFormer\nAll Months', 
                'CrossFormer\nMAMJJA Months', 
                'CrossFormer\nSONDJF Months']
    inds = [0, 9, 19, 29, 39, 49, 59, 69, 79, 89] # Lead times to plot on the score card

    T, Nforecast_days = base_score.shape

    ### Create the matrix to hold displayed values.
    display_values = np.ones((Nrows, Nprediction_steps))

    # Metric scores for all months
    display_values[0,:] = np.nanmean(base_score, axis = 0)[inds]#[::int(Nforecast_days/Nprediction_steps)] # Base predictions have 0% change/improvement since that is the base level
    display_values[1,:] = np.nanmean(prediction_score, axis = 0)[inds]#[::int(Nforecast_days/Nprediction_steps)]

    # Metric scores for all spring and summer months
    ind_summer = np.where( (months >= 3) & (months <= 8) )[0]
    display_values[2,:] = np.nanmean(prediction_score[ind_summer,:], axis = 0)[inds]#[::int(Nforecast_days/Nprediction_steps)]

    # Metric scores for all fall and winter months
    ind_winter = np.where( (months >= 9) | (months <= 2) )[0]
    display_values[3,:] = np.nanmean(prediction_score[ind_winter,:], axis = 0)[inds]#[::int(Nforecast_days/Nprediction_steps)]


    ### Create the matrix to make the table of.
    table_plot = np.ones((Nrows, Nprediction_steps))

    # Percent change relative to all months
    table_plot[0,:] = 0 # Base scores have 0% change/improvement since they are the base level
    table_plot[1,:] = quantify_change(display_values[0,:], display_values[1,:], score)
    # table_plot[1,:] = ((display_values[1,:] - display_values[0,:]) / display_values[0,:]) * 100
    # table_plot[1,:] = np.nanmean(percent_change, axis = 0)[inds]#[::int(Nforecast_days/Nprediction_steps)]

    # Percent change for all spring and summer months
    table_plot[2,:] = quantify_change(display_values[0,:], display_values[2,:], score)
    # table_plot[2,:] = ((display_values[2,:] - display_values[0,:]) / display_values[0,:]) * 100
    # table_plot[2,:] = np.nanmean(percent_change[ind_summer,:], axis = 0)[inds]#[::int(Nforecast_days/Nprediction_steps)]

    # Percent change for all fall and winter months
    table_plot[3,:] = quantify_change(display_values[0,:], display_values[3,:], score)
    # table_plot[3,:] = ((display_values[3,:] - display_values[0,:]) / display_values[0,:]) * 100
    # table_plot[3,:] = np.nanmean(percent_change[ind_winter,:], axis = 0)[inds]#[::int(Nforecast_days/Nprediction_steps)]

    # For squared error, improvement is lower scores (reverse change for lower values is improvement)
    # table_plot = table_plot if score == 'acc' else -1 * table_plot

    # Determine confidence intervals and save as .csv files
    if conf_interval is not None:
        import pandas as pds
        # May add a check if conf_interval is a tuple of two lists or not

        # For now, assume conf_interval is a tuple of two arrays (shape time x forecast_length)
        
        # Average confidence intervals in time
        low_interval = np.nanmean(conf_interval[0], axis = 0)[inds]
        high_interval = np.nanmean(conf_interval[1], axis = 0)[inds]

        # Average confidence intervals for MAMJJA and SONDJF months
        low_interval_sum = np.nanmean(conf_interval[0][ind_summer], axis = 0)[inds]
        high_interval_sum = np.nanmean(conf_interval[1][ind_summer], axis = 0)[inds]

        # SONDJF Months
        low_interval_win = np.nanmean(conf_interval[0][ind_winter], axis = 0)[inds]
        high_interval_win = np.nanmean(conf_interval[1][ind_winter], axis = 0)[inds]

        # Determine percent changes
        change_conf_interval = np.array([
            [i + 1 for i in inds], # Forecast day
            quantify_change(display_values[0,:], low_interval, score), # Low interval
            quantify_change(display_values[0,:], high_interval, score), # High interval
            quantify_change(display_values[0,:], low_interval_sum, score), # Low interval "summer"
            quantify_change(display_values[0,:], high_interval_sum, score), # High interval "summer"
            quantify_change(display_values[0,:], low_interval_win, score), # Low interval "winter"
            quantify_change(display_values[0,:], high_interval_win, score), # High interval "winter"
        ])
        
        # Convert to pandas DataFrame

        conf_interval_df = pds.DataFrame(
            change_conf_interval.T, 
            columns = [
                "forecast_day", 
                "low_interval", 
                "high_interval", 
                "low_interval_summer",
                "high_interval_summer",
                "low_interval_winter",
                "high_interval_winter",
            ],
        )

        # Write the confidence intervals
        conf_interval_fn = "score_card_confidence_intervals_%s_%s_%s.csv"%(score, variable, label)
        conf_interval_df.to_csv(conf_interval_fn, sep = ",")

    # Colorbar information
    clevs = np.arange(cmin, cmax + cint, cint)
    nlevs = len(clevs)-2

    # Create the color in the colorbar
    if nlevs % 2 == 0:
        ncolors = int(np.floor(nlevs/2))
        grays = [(0.95, 0.95, 0.95)]
    else:
        ncolors = int(np.floor(nlevs/2))
        grays = [(0.95, 0.95, 0.95), (0.95, 0.95, 0.95)]

    reds = sns.color_palette('Reds_r', ncolors)
    blues = sns.color_palette('Blues', ncolors)
 
    # Create the colormap
    cmap = mcolors.ListedColormap(reds + grays + blues, name = 'rb_scorecard')
    # norm = mcolors.BoundaryNorm(clevs, cmap.N, extend = 'both')

    # cmap = plt.get_cmap('Spectral', lut = nlevs) #Another color being 'coolwarm'

    # Initialize the figure
    fig, axes = plt.subplots(figsize = [20, 4], nrows = Nrows, ncols = 1)
    plt.subplots_adjust(hspace = 0.09)

    # Make the tables
    for row in range(Nrows):
        ax = axes[row]

        # The matrix must be 2D for imshow
        im_plot = np.zeros((1, Nprediction_steps))
        im_plot[0,:] = table_plot[row,:]

        if row == 0:
            # vmin and vmax were selected to tune the type of 'gray' in the gray colormap
            im = ax.imshow(im_plot, vmin = -4, vmax = 1, cmap = 'gray',
                           interpolation = 'nearest')
        else:
            im = ax.imshow(im_plot, vmin = cmin, vmax = cmax, cmap = cmap, 
                           interpolation = 'nearest')


        # Add numerical values/text to the table
        thresh = cmin * 8.0/10 #(np.nanmax(table_plot) + np.nanmin(table_plot))/2
        for j in range(Nprediction_steps):
            # Color the text
            # color = im.cmap(nlevs) if table_plot[i, j] < thresh else im.cmap(0)
            color = 'white' if np.abs(table_plot[row, j]) > np.abs(thresh) else 'black' # if np.abs(table_plot[row, j]) <= 5 else 'white'

            # AMake the text information
            if score == 'acc':
                text = format(display_values[row, j], '4.2f')
            elif np.nanmean(display_values[row, j]) < 1:
                text = format(display_values[row, j], '0.2f')
            else:
                text = format(display_values[row, j], '0.3g')

            # Add the text
            ax.text(j, 0, text, ha = 'center', va = 'center', color = color, fontsize = 16)

            # Add a white border between cells
            rect = plt.Rectangle((j-0.5, 0-0.5), 1, 1, fill = False, color = 'white', linewidth = 1.5)
            ax.add_patch(rect)
        # Set the ticks
        if row == (Nrows - 1):
            ax.set_xticks(np.arange(Nprediction_steps))

            # Tick labels
            xticks = np.arange(0, Nforecast_days+1, Nprediction_steps)
            xticks[0] = xticks[0] + 1
            ax.set_xticklabels(xticks, fontsize = 16)

            # Set the label
            ax.set_xlabel('Lead Time [days]', fontsize = 16)

        else:
            ax.set_xticks([])

            ax.set_xticklabels('')
        
        # Set y ticks with the corresponding label
        ax.set_yticks(np.arange(1))

        ax.set_yticklabels([y_labels[row]], fontsize = 16)

        # Set the spines/grid lines between each table cell
        for spine in ax.spines.values():
            spine.set_edgecolor('#808080')
            spine.set_linewidth(2.0)

        
    if score == 'acc':
        fig.suptitle('%s %s'%(full_names[variable], score.upper()), fontsize = 16)
    else:
        fig.suptitle('%s %s (%s)'%(full_names[variable], score.upper(), units[variable]), fontsize = 16)

    # Set the colorbar
    cbax = fig.add_axes([0.320, -0.10, 0.385, 0.045])

    # Add the colorbar
    cbar = fig.colorbar(im, cax = cbax, extend = 'both', orientation = 'horizontal')

    interval = 2 if score == 'acc' else 3

    # Set the ticks
    cbar.set_ticks(np.round(np.arange(cmin, cmax + cint, interval)))
    cbar.set_label(r'Worse $\leftarrow$ %% difference in %s vs Climatology $\rightarrow$ Better'%score.upper(), fontsize = 16)
    for i in cbar.ax.xaxis.get_ticklabels():
        i.set_size(14)

    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)


def plot_ffts(
        true_labels, 
        predicted_labels, 
        hour: int = 24
    ) -> None:
    '''
    Plot the Fourier transforms for a truth and prediction dataset.

    Inputs:
        :param true_labels: The true labels to plotted
        :param predicted_labels: Model predictions to be plotted
        :param hour: Forecast hour/lead time (in hours) of model predictions
    '''
    # Make the fast Fourier transforms (FFTs)
    true_ffts = fft.fft(true_labels.flatten())
    predicted_ffts = fft.fft(predicted_labels.flatten())

    # Obtain the spectrum by computing the modulus of the FFTs
    true_spectrum = np.real(true_ffts)**2 + np.imag(true_ffts)**2
    predicted_spectrum = np.real(predicted_ffts)**2 + np.imag(predicted_ffts)**2


    # Initialize the plots
    fig, ax = plt.subplots(figsize = [10, 10])

    # Plot the data
    ax.plot(true_spectrum[1:101], 'r', linewidth = 1.5, label = 'True Labels')
    ax.plot(predicted_spectrum[1:101], 'b', linewidth = 1.5, label = 'Predicted Labels')

    # Add the legend
    ax.legend(loc = 'upper right')

    # Add labels
    ax.set_ylabel('Power Spectra', fontsize = 14)
    ax.set_xlabel('Wavenumber', fontsize = 14)

    # Set tick size
    for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
        i.set_size(14)

    # Save the figure
    plt.savefig('spatial_power_spectra_%02d_day_forecast.png'%int(hour/24))


def plot_metric_on_existing_figure(
        ax,
        metric, 
        lead_time, 
        metric_name, 
        var_name, 
        title,
        color = 'k',
        climatology = None, 
        persistence = None, 
        add_label = True,
        add_variation = False, 
        suppress_spegatti_lines = False,
        label = 'CrossFormer'
        ) -> None:
    '''
    Create plot of a metric against forecast lead time for an existing figure. Plot style varies with parameters, 
    it can include climatology and persistence skill plots, a speggatti plot of multiple 
    forecasts skill scores, or shading of one standard deviation

    Input:
    :param ax: Axes object for the figure being plotted on
    :param metric: The metric to plot (np.ndarray). If shape is num_forecast_steps, plots metric. 
                   If shape is n_forecasts x num_forecast_steps, plots average of metric (bold) and 
                   speggatti plot for each forecast if add_variation = False, else plots average of
                   metric and adds shading for 1 standard deviation of metric.
    :param lead_time: Lead time of each forecast step (x axis of plot; np.ndarray of shape num_forecast_steps) 
    :param metric_name: Name of the metric being plotted
    :param var_name: Name variable being plotted. Must be a key in full_names and units
    :param climatology: Metric score for climatology forecasts (np.ndarray of shape num_forecast_steps); if None, climatology is not plotted
    :param persistence: Metric score for persistence forecasts (np.ndarray of shape num_forecast_steps); if None, persistence is not plotted
    :param title: The title for the plot
    :param color: Color of the main line plot
    :param add_label: Boolean; Add label for y-axis
    :param add_variation: Boolean; Add shading indicating variation in metric skill (ndim of metric must be 2)
    :param suppress_spegatti_lines: Boolean; Suppress the lighter spegatti plots when variation is not added
    :param label: Label of the metric on the legend
    '''

    # Determine the average of metric if necessary
    if len(metric.shape) > 1:
        metric_average = np.nanmean(metric, axis = 0)
    else:
        metric_average = metric

    # Determine the standard deviation of metric if necessary
    if add_variation:
        metric_std = np.nanstd(metric, axis = 0)

    
    # Set the title
    ax.set_title(title, fontsize = 22)
    
    # Make a speggatti plot if specified
    if (len(metric.shape) > 1) & (add_variation == False):
        I, J = metric.shape

        if suppress_spegatti_lines is False:
            # One line for each forecast
            for i in range(I):
                ax.plot(lead_time, metric[i,:], color = 'grey', linewidth = 0.5)

    # Plot average/metric values
    ax.plot(lead_time, metric_average, color = color, linewidth = 2.5, label = label)

    # Add the shading for standard deviation if specified
    if add_variation:
        color_shade = 'grey' if color == 'k' else color
        ax.fill_between(lead_time, metric_average, metric_average + metric_std, color = color_shade, alpha = 0.5)
        ax.fill_between(lead_time, metric_average, metric_average - metric_std, color = color_shade, alpha = 0.5)

    # Plot climatology if designated
    if climatology is not None:
        ax.plot(lead_time, np.nanmean(climatology, axis = 0), color = 'b', linewidth = 2.5, label = 'Climatology')

    # Plot persistence if designated
    if persistence is not None:
        ax.plot(lead_time, np.nanmean(persistence, axis = 0), color = 'r', linewidth = 2.5, label = 'Persistence')

    # Add a legend if climatology and/or persistence was plotted
    if (climatology is not None) | (persistence is not None):
        ax.legend(fontsize = 22)
        
    # Add labels
    if add_label:
        ax.set_ylabel('%s [%s]'%(metric_name.upper(), units[var_name]), fontsize = 22)
    ax.set_xlabel('Lead Time [Days]', fontsize = 22)
    # ax.set_xlabel('Forecast Day', fontsize = 18)

    # Set the tick size
    for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
        i.set_size(22)


def plot_map_on_existing_figure(
        ax,
        data, 
        lat, 
        lon, 
        cmap,
        vmin: float = 0,
        vmax: float = 0.8,
        ylabel: str = 'tmp',
        set_lat_ticks: bool = True,
        set_lon_ticks: bool = True
        ):
    '''
    Create a map data over Africa for an existing figure
    
    Inputs:
    :param ax: Axes object for the figure being plotted on
    :param data: Data that will be plotted (np.ndarray of shape lat x lon)
    :param lat: Latitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param cmap: Color map for the map
    :param vmin: Minimum color value to show on the color map
    :param vmax: Maximum value to show on the color map
    :param ylabel: Label for the y-axis
    :param set_lat_ticks: Boolean; Add latittude tick labels (map has no tick labels if false)
    :param set_lon_ticks: Boolean; Add longitude tick labels (map has no tick labels if false)

    Outputs:
    :param cs: The pcolormesh object plotted (for creating a colorbar)
    '''
    
    # Subset information
    lower_lat = subset_information['africa']['map_extent'][0]; upper_lat = subset_information['africa']['map_extent'][1]
    lower_lon = subset_information['africa']['map_extent'][2]; upper_lon = subset_information['africa']['map_extent'][3]
    
    # Lonitude and latitude tick information
    lat_int = 10
    lon_int = 20
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    LonFormatter = cticker.LongitudeFormatter()
    LatFormatter = cticker.LatitudeFormatter()
    empty_vertical_formatter = cticker.LatitudeFormatter(cardinal_labels = {'north': '', 'south': ''})
    empty_horizontal_formatter = cticker.LatitudeFormatter(cardinal_labels = {'east': '', 'west': ''})
    
    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.PlateCarree()
    
    # Add ocean features
    ax.add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

    # Add coastlines and country borders
    ax.coastlines(edgecolor = 'black', zorder = 3)
    ax.add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

    # Adjust the ticks
    ax.set_xticks(LonLabel, crs = data_proj)
    ax.set_yticks(LatLabel, crs = data_proj)

    # Set lon and lat ticks
    if set_lat_ticks & set_lon_ticks:
        ax.set_xticklabels(LonLabel, fontsize = 22)
        ax.xaxis.set_major_formatter(LonFormatter)

        ax.set_yticklabels(LatLabel, fontsize = 22)  
        ax.yaxis.set_major_formatter(LatFormatter)

        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize = 22)

    # Only set lon ticks and remove lat tick labels
    elif set_lon_ticks & (not set_lat_ticks):
        ax.set_xticklabels(LonLabel, fontsize = 22)
        ax.xaxis.set_major_formatter(LonFormatter)

        ax.yaxis.set_major_formatter(empty_horizontal_formatter)
        ax.set_yticklabels('', fontsize = 0)

    # Only set lat ticks and remove lon tick labels
    elif set_lat_ticks & (not set_lon_ticks):
        ax.set_yticklabels(LatLabel, fontsize = 22)  
        ax.yaxis.set_major_formatter(LatFormatter)

        ax.xaxis.set_major_formatter(empty_vertical_formatter)
        ax.set_xticklabels('', fontsize = 0)

        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize = 22)

    # Remove lat and lon tick labels
    else:
        ax.yaxis.set_major_formatter(empty_horizontal_formatter)
        ax.set_yticklabels('', fontsize = 0)

        ax.xaxis.set_major_formatter(empty_vertical_formatter)
        ax.set_xticklabels('', fontsize = 0)

    # Plot the data
    cs = ax.pcolormesh(lon, lat, data, vmin = vmin, vmax = vmax,
                            cmap = cmap, transform = data_proj, zorder = 1)

    # Set the map extent
    ax.set_extent([lower_lon, upper_lon, lower_lat, upper_lat])

    return cs


def plot_classification_metrics(
    metrics, 
    lead_times,
    metric_labels,
    classification_variable,
    colors: list[str] = ['k', 'r', 'b', 'darkgreen', 'orange'],
    add_variation: bool = False,
    path: str = './', 
    savename: str = 'tmp_scorecard.png',
    ) -> None:
    """
    Make a plot of five different classification metrics

    Inputs:
    :param metrics: List of classification metrics to plot
    :param lead_times: Lead times to plot the metrics against
    :param metric_labels: List of names of the classification metrics, in the same order as metrics
    :param classification_variable: Variable the classification metric is for
    :param colors: List of colors for each metric being plotted
    :param add_variation: Add variation shading to the metric plots
    :param path: The path to the directory where the scorecard will be saved
    :param savename: The save/file name the scorecard will be saved as
    """

    # Initialize the figure
    fig, ax = plt.subplots(figsize = [12, 12], nrows = 1, ncols = 1)

    # Set the title
    fig.suptitle(classification_variable, y = 0.92, fontsize = 22)

    # Plot the metrics
    for n, (metric, metric_label) in enumerate(zip(metrics, metric_labels)):
        plot_metric_on_existing_figure(
            ax,
            metric, 
            lead_times, 
            '', 
            '', 
            '',
            color = colors[n],
            climatology = None, 
            persistence = None, 
            add_variation = add_variation, 
            label = metric_label,
            add_label = False,
            suppress_spegatti_lines = True,
        )

    # Make the legend
    ax.legend(fontsize = 22)

    # Set tick limits and labels
    # ax.set_ylim([0, 1])
    ax.set_ylabel('Classification Metrics', fontsize = 22)
    ax.set_xlabel('Lead Time', fontsize = 22)

    for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
        i.set_size(22)

    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)    


def plot_map(
    data, 
    lat, lon, 
    label,
    title: str = 'Title',
    cmin: int = 0,
    cmax: int = 1,
    path: str = './', 
    savename: str = 'tmp.png'
    ) -> None:
    """
    Make a single map of a given dataset

    Inputs:
    :param data: Data that will be plotted (np.ndarray of shape lat x lon)
    :param lat: Latitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param lon: Longitudes labels for y and y_pred (np.ndarray with shape lat x lon)
    :param label: Name/label of the data being plotted
    :param title: Title of the figure
    :param cmin: Minimum value of the colorbar and of the data shown
    :param cmax: Maximum value of the colorbar and of the data shown
    :param path: The path to the directory where the scorecard will be saved
    :param savename: The save/file name the scorecard will be saved as
    """

    # Colorbar information
    cint = (cmax - cmin)/20
    
    clevs = np.arange(cmin, cmax + cint, cint)
    nlevs = len(clevs)
        
    cmap = plt.get_cmap(name = 'Reds', lut = nlevs)
    
    # Subset information
    lower_lat = subset_information['africa']['map_extent'][0]; upper_lat = subset_information['africa']['map_extent'][1]
    lower_lon = subset_information['africa']['map_extent'][2]; upper_lon = subset_information['africa']['map_extent'][3]
    
    # Lonitude and latitude tick information
    lat_int = 10
    lon_int = 20
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    LonFormatter = cticker.LongitudeFormatter()
    LatFormatter = cticker.LatitudeFormatter()

    # Projection information
    data_proj = ccrs.PlateCarree()
    fig_proj  = ccrs.PlateCarree()

    # Initialize the figure
    fig, ax = plt.subplots(figsize = [12, 12], nrows = 1, ncols = 1, subplot_kw = {'projection': fig_proj})

    # Set the title
    fig.suptitle(title, fontsize = 22, y = 0.92)

    # Add ocean features
    ax.add_feature(cfeature.OCEAN, facecolor = 'white', edgecolor = 'white', zorder = 2)

    # Add coastlines and country borders
    ax.coastlines(edgecolor = 'black', zorder = 3)
    ax.add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

    # Adjust the ticks
    ax.set_xticks(LonLabel, crs = data_proj)
    ax.set_yticks(LatLabel, crs = data_proj)

    # Set lon and lat ticks
    ax.set_xticklabels(LonLabel, fontsize = 22)
    ax.xaxis.set_major_formatter(LonFormatter)

    ax.set_yticklabels(LatLabel, fontsize = 22)  
    ax.yaxis.set_major_formatter(LatFormatter)

    # Plot the data
    cs = ax.pcolormesh(lon, lat, data, vmin = cmin, vmax = cmax,
                            cmap = cmap, transform = data_proj, zorder = 1)

    # Set the map extent
    ax.set_extent([lower_lon, upper_lon, lower_lat, upper_lat])

    # Make the colorbar
    cbax = fig.add_axes([0.15, 0.02, 0.73, 0.04])
    cbar = plt.colorbar(cs, cbax, cmap = cmap, extend = None, orientation = 'horizontal')# , shrink = shrink)

    # Set the colorbar label
    cbar.ax.set_xlabel('%s'%(label), fontsize = 22)

    # Set the colorbar tick size
    for i in cbar.ax.xaxis.get_ticklabels():
        i.set_size(22)

    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)  


def make_barplot(bars, labels, bars_std = None, title = 'title', ylabel = 'importances', path = './', savename = 'tmp.png'):
    '''
    Make a bar plot of a sequence of values and save it.

    Inputs:
    :param bars: Bar heights.
    :param labels: Tick label for each bar.
    :param bars_std: Optional error-bar lengths. None draws no error bars.
    :param title: Figure title.
    :param ylabel: Y-axis label.
    :param path: Directory the figure is saved in.
    :param savename: Filename the figure is saved as.

    Outputs:
    :param result: None. The figure is saved and shown.
    '''

    # Make the plot
    fig, ax = plt.subplots(figsize = [12, 8])

    # Set the title
    ax.set_title(title, fontsize = 18)

    # Make the barplot
    ax.bar(
        np.arange(0, 1.2*len(bars), 1.2), 
        bars, 
        width = 0.8, 
        yerr = bars_std, 
        tick_label = labels, 
        capsize = 4.0, 
        facecolor = '#069AF3', 
        edgecolor = 'k'
    )

    # Floor the y limit at 0
    ylims = ax.get_ylim()
    ax.set_ylim([0, ylims[1]])

    ax.set_ylabel(ylabel, fontsize = 18)

    # Set tick sizes
    for i in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels():
        i.set_size(18)

    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)

def create_regional_boxes(
        lc, 
        lat, 
        lon, 
        legend_labels, 
        path: str = './',
        savename: str = 'tmp.png', 
        ) -> None:
    '''
    Create a map displaying land cover and how the map is split into different subregions

    Inputs:
    :param lc: Land cover data to plot
    :param lat: Latitudes for the land cover
    :param lon: Longitudes for the land cover
    :param legend_labels: List of labels for all possible land cover types for the legend
    :param path: Directory the figure is saved in
    :param savename: Filename the figure is saved as
    '''

    # Subset information
    lower_lat = subset_information['africa']['map_extent'][0]; upper_lat = subset_information['africa']['map_extent'][1]
    lower_lon = subset_information['africa']['map_extent'][2]; upper_lon = subset_information['africa']['map_extent'][3]

    # Set the borders of the subregions
    borders = [ # Order is [min_lat, max_lat, min_lon, max_lon] 
        [4, 15, 340, 28], # (min and max lon refer to western 
        [-10, 4, 8, 28],  # and eastern lon respectively)
        [-10, 15, 28, 52],
        [-35, -10, 9, 51],
    ]

    labels = [
        'SL', # Sahel
        'CB', # Congo Basin
        'EA', # Eastern Africa
        'SA', # Southern Africa
    ]

    colors = [ # Using colors from a Google Earth example (https://developers.google.com/earth-engine/guides/image_visualization#colab-python_8)
        '#aec3d4', # Water
        '#152106', # Evergreen Needleleaf
        '#225129', # Evergreen Broadleaf
        '#369b47', # Deciduous Needleleaf
        '#30eb5b', # Deciduous Broadleaf
        '#387242', # Mixed Forest
        '#6a2325', # Closed Shrubland
        '#c3aa69', # Open Shrublands
        '#b76031', # Woody Savannas
        '#d9903d', # Savannas
        '#91af40', # Grasslands
        '#111149', # Permanent Wetlands
        '#ff0000', # Croplands; Use the AI suggested color for better visibility
        # '#cdb33b', # Croplands
        '#cc0013', # Urban and Built Up
        '#33280d', # Cropland and Natural Vegetation Mosaic
        '#d7cdcc', # Snow and Ice
        '#f7e084', # Baren/Sparsely Vegetated
    ]

    # Determine which classes to exclude in the legend based on infrequent use (nearly invisible)
    classes = np.arange(0, 16+1)
    exclude_classes = np.array([np.nansum(lc == land_class) <= 100 for land_class in classes])
    exclude_indices = np.where(exclude_classes == True)[0]

    # Colorbar information
    cmin = 0; cmax = 16
    clevs = np.arange(cmin, cmax + 1)
    nlevs = len(clevs)
    cmap = mcolors.ListedColormap(colors)

    # Lonitude and latitude tick information
    lat_int = 10
    lon_int = 20
    
    LatLabel = np.arange(-90, 90, lat_int)
    LonLabel = np.arange(-180, 180, lon_int)
    
    LonFormatter = cticker.LongitudeFormatter()
    LatFormatter = cticker.LatitudeFormatter()

    # Projection information
    proj = ccrs.PlateCarree()

    # Initialize the figure
    fig = plt.figure(figsize = [20,20])
    ax = fig.add_subplot(1,1,1, projection = proj)

    # Add coastlines and country borders
    ax.coastlines(edgecolor = 'black', zorder = 3)
    ax.add_feature(cfeature.BORDERS, facecolor = 'none', edgecolor = 'black', zorder = 3)

	# Plot the land cover
    cs = ax.pcolormesh(lon, lat, lc, vmin = cmin, vmax = cmax, cmap = cmap, transform = proj, zorder = 1)

	# Set the tick formatting
    ax.set_yticklabels(LatLabel, fontsize = 26)
    ax.yaxis.set_major_formatter(LatFormatter)
    
    ax.set_xticklabels(LonLabel, fontsize = 26)
    ax.xaxis.set_major_formatter(LonFormatter)
    
    # Adjust the ticks
    ax.set_xticks(LonLabel, crs = proj)
    ax.set_yticks(LatLabel, crs = proj)
    
    # Add regional boxes
    for border, label in zip(borders, labels):
        # Determine borders and rectangular box information
        # Adjust to -180 to 180 longitude format for plotting mpatches.Rectangle
        height = border[1] - border[0]
        min_lat = border[0]
        if border[2] > 180:
            min_lon = border[2] - 360
        else:
            min_lon = border[2]

        if border[3] > 180:
            max_lon = border[3] - 360
        else:
            max_lon = border[3]
        width = max_lon - min_lon

        # Make the box for the region
        ax.add_patch(mpatches.Rectangle(xy = [min_lon, min_lat], 
                                        width = width, 
                                        height = height, 
                                        facecolor = 'none', 
                                        edgecolor = 'k', 
                                        linewidth = 4, 
                                        transform = proj, 
                                        zorder = 4))
        
        # Determine the label location
        if (min_lon > 180) & (max_lon < 180):
            central_lon = (min_lon - max_lon)/2
        else:
            central_lon = (min_lon + max_lon)/2
        # Add the label for the border
        ax.text(min_lon+1,#central_lon,           # Longitude (x) coordinate
                border[0]+1,#np.mean(border[:2]), # Latitude (y) coordinate
                label,
                color = 'k',
                bbox = dict(facecolor = 'white', edgecolor = None),
                fontsize = 26)

    # Set the map extent
    ax.set_extent([lower_lon, upper_lon, lower_lat, upper_lat])

    # Make the patches for labels
    boxes = [mpatches.Rectangle((0,0), 2, 1, facecolor = color, edgecolor = 'k', label = label.title()) for color, label in zip(colors, legend_labels)]

    # Remove classes with few pixels
    for ind in reversed(exclude_indices):
        boxes.pop(ind)

    # Add boxes indicating significance colors
    fig.legend(handles = boxes, bbox_to_anchor = (1.28, 0.89), frameon = False, ncols = 1, fontsize = 26)

    # Save the figure
    plt.savefig('%s/%s'%(path, savename), bbox_inches = 'tight')
    plt.show(block = False)
    plt.close()

# Main function loads in data and makes figures to test functions and tune figure parameters
if __name__ == '__main__':
    import zarr
    import numpy as np
    import imageio
    from datetime import datetime, timedelta
    from netCDF4 import Dataset
    from glob import glob
    # from plotting import make_drought_fingerprint_plot

    # Type of figure to make/test
    make_score_card = True
    make_spectra_plot = False
    create_fingerprint_plot = False

    if make_score_card:
        import pandas as pd
        from utils import get_metric_information, new_sort

        # Initialize variables to be loaded and made
        metrics = {}
        climatology = {}
        persistence = {}
        n = 0

        # Create date information
        start_date = datetime(2001, 1, 1); Ndays = 365
        dates = np.array([start_date + timedelta(days = day) for day in range(Ndays)])
        months = np.array([date.month for date in dates])

        # Determine the path to data to load
        data_path = '%s/forecasts/metrics'%'/ourdisk/hpc/ai2es/sedris/results/rotation_00/'

        # Collect all files to load
        files = glob('%s/2023*T00Z_africa.csv'%(data_path), recursive = True)
        clim_files = glob('%s/climatology/rotation_1/africa_clim_2001-*.nc'%('/ourdisk/hpc/ai2es/sedris/results'), recursive = True)
        persist_files = glob('%s/persistence/rotation_01/africa_persist_2001-*.nc'%('/ourdisk/hpc/ai2es/sedris/results'), recursive = True)

        # Load the metric data + climatology and persistence data
        for m, file in enumerate(new_sort(files)[:150]):
            # Load the metric information
            metrics[n] = pd.read_csv(file, sep = ',',
                                    index_col = 0, 
                                    header = 0,
                                    nrows = 90)
    
            
            # Load climatology metrics
            with Dataset(clim_files[m], 'r') as nc:
                climatology[m] = {}
                for key in nc.variables.keys():
                    climatology[m][key] = nc.variables[key][:]

            # Load persistence metrics
            with Dataset(persist_files[n], 'r') as nc:
                persistence[m] = {}
                for key in nc.variables.keys():
                    persistence[n][key] = nc.variables[key][:]

            n = n + 1

        # Reorganize data to time x forecast day

        # Initialize datasets
        metrics_names = []
        metric_list = {}
        clim_list = {}
        persist_list = {}
        percent_change = {}
        for metric in metrics[0].keys():
            if metric in ['time', 'latitude', 'longitude', 'forecast_step', 'datetime']: # These include time and forecast_step, which is what the metrics are plotted against
                continue
            
            # Collect individual metric information
            metric_name, var_name, level = get_metric_information(metric)

            # Convert dictionary information of a variable and metric into arrays of size N_forecasts x forecast_length
            metric_list[metric] = []
            clim_list[metric] = []
            persist_list[metric] = []
            for key in metrics.keys():
                # Get the metric (each list entry has length forecast_length)
                metric_list[metric].append(metrics[key][metric])
                clim_list[metric].append(climatology[key][metric])
                persist_list[metric].append(persistence[key][metric])

            metrics_names.append(metric)

            # Turn the lists into arrays (they will stack along axis = 0, to give the shape N_forecasts x forecast_length)
            metric_list[metric] = np.array(metric_list[metric])
            clim_list[metric] = np.array(clim_list[metric])
            persist_list[metric] = np.array(persist_list[metric])
        
        # Make/test the score cards
        make_score_cards(clim_list['%s_%s'%('rmse', 'swvl1')], metric_list['%s_%s'%('rmse', 'swvl1')], 
                         months[:150], variable = 'swvl1', score = 'rmse', path = './', savename = 'tmp_scorecard.png')

    if make_spectra_plot:
        # Date information
        year = 2018

        hours = np.arange(24, 2160+1, 24)
        start = datetime(2018, 6, 1)
        start_str = start.isoformat()

        # Load true labels for specific year
        root = zarr.open_group('../credit_datasets/surface.%d.zarr'%year)
        # root = zarr.open_group('../credit_datasets/diagnostic.%d.zarr'%year)
        true = root['tp'][:]

        for hour in hours:
            print('Forecast %d day'%int(hour/24))
            # Load the model prediction for each forecast hour
            with Dataset('../backup_credit/forecasts/%sZ/pred_%sZ_%03d.nc'%(start_str[:-6], start_str[:-6], hour), 'r') as nc:
            # with Dataset('/scratch/rarrell/credit_model_single_step/forecasts/%sZ/pred_%sZ_%03d.nc'%(start_str[:-6], start_str[:-6], hour), 'r') as nc:
                pred = nc.variables['tp'][:]
                print(pred.shape)
            
            # Make spectral plots
            plot_ffts(true[int(hour/24),:,:], pred, hour)

        # Make all the spectral plots into a list, to be turned into a small video to examine spectral evolution in forecast lead time
        images = []
        figures = glob('spatial_power_spectra_*_day_forecast.png', recursive = True)
        figures = np.sort(figures)
        for figure in figures:
            images.append(imageio.imread(figure))

        # Make the gif
        sname = 'spatial_precipitation_spectra_gif.mp4'
        imageio.mimsave('%s'%(sname), images, format = 'FFMPEG')

    if create_fingerprint_plot:
        # Variables to plot
        var = 'precipitation'
        # var = 'soil moisture'
        variable = []

        # Different regions to examine
        # Southwestern US
        # region = 'Southwestern US
        # lower_lat = 30
        # upper_lat = 40
        # lower_lon = 240
        # upper_lon = 255

        # Southern US
        # region = 'Southern US'
        # lower_lat = 29
        # upper_lat = 36
        # lower_lon = 258
        # upper_lon = 274

        # Central US
        # region = 'Central US'
        # lower_lat = 35
        # upper_lat = 42
        # lower_lon = 265
        # upper_lon = 275

        # Eastern Africa
        region = 'Eastern Africa'
        lower_lat = -5
        upper_lat = 20
        lower_lon = 35
        upper_lon = 52

        # Date information
        years = np.arange(2000, 2024)

        # Load the true labels
        for year in years:
            print(year)

            # Determine the filename and sname
            if var == 'precipitation':
                filename = '../credit_datasets/surface.%d.zarr'%year
                sname = 'tp'
            elif var == 'soil moisture':
                filename = '../credit_datasets/diagnostic.%d.zarr'%year
                sname = 'swvl1'

            # Load the true labels
            root = zarr.open_group(filename)
            # print(np.nanmin(root[sname][:]), np.nanmax(root[sname][:]), np.nanmean(root[sname][:]))

            # Subset to the specified region
            lon_ind = np.where( (root['longitude'][0,:] >= lower_lon) & (root['longitude'][0,:] <= upper_lon) )[0]
            lat_ind = np.where( (root['latitude'][:,0] >= lower_lat) & (root['latitude'][:,0] <= upper_lat) )[0]

            # Perform the spatial average to obtain a time series
            tmp = np.nanmean(root[sname][:,:,lon_ind], axis = -1)
            # tmp = np.nanmean(np.abs(root[sname][:,:,lon_ind]), axis = -1)
            variable.append(np.nanmean(tmp[:,lat_ind], axis = -1))

        variable = np.concatenate(variable)

        # Obtain the datetime label
        start = datetime(2000, 1, 1)
        times = np.array([start + timedelta(days = t) for t in range(variable.size)])

        # Collevt the start time of the drought fingerprint plot
        start = datetime(2018, 9, 1)

        # Start time in a string format
        start_str = (start - timedelta(days = 90)).isoformat()

        # List of hours to load predictions for
        hours = np.arange(24, 2160+1, 24)

        # Load in predictions
        prediction = []
        for hour in hours:
            print('Forecast %d day'%int(hour/24))

            # Determine the filename and sname
            if var == 'precipitation':
                filename = '../backup_credit/forecasts/%sZ/pred_%sZ_%03d.nc'%(start_str[:-6], start_str[:-6], hour)
                sname = 'tp'
            elif var == 'soil moisture':
                filename = '/scratch/rarrell/credit_model_single_step/forecasts/%sZ/pred_%sZ_%03d.nc'%(start_str[:-6], start_str[:-6], hour)
                sname = 'swvl1'

            # Load thee data
            with Dataset(filename, 'r') as nc:
                tmp = np.nanmean(nc.variables[sname][:])
                prediction.append(tmp)
        
        # Turn the predictions into an array
        prediction = np.array(prediction)

        # Make/test the drought fingerprint plot
        make_modified_fingerprint_plot(variable, prediction, times, start, variable = var, region = region)
