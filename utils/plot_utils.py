import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import holoviews as hv
hv.extension('bokeh')
from bokeh.plotting import show

from .print_utils import p0



def plot_maps(list_map, img_names, c_maps, save_plot=False, plot_title="plot.pdf"):
    size = len(list_map)
    fig, axs = plt.subplots(1, size, figsize=(size*2, size*2))  

    for i in range(size):
        cax = axs[i].imshow(list_map[i], cmap=c_maps[i])  
        axs[i].set_title(
            img_names[i]
        )  
        axs[i].axis("off")  
        cbar = fig.colorbar(cax, ax=axs[i], orientation='horizontal', fraction=0.046, pad=0.02, extend='both')
        cbar.minorticks_on()

    plt.tight_layout()
    
    if save_plot:
        plt.savefig(plot_title, format=os.path.splitext(plot_title)[-1][1:], bbox_inches='tight')
        p0(f"{plot_title} is saved.")

    plt.show()


'''
# Example usage:
score_arrays_with_titles = [
    (dice_scores, 'Dice'),
    (ssim_scores, 'SSIM'),
    (psnr_scores, 'PSNR')
]
build_dynamic_box_whisker_df(score_arrays_with_titles, 'Metric', 'Score')
'''
def plot_box_whisker(score_arrays_with_titles, x_axis_title, y_axis_title, w=800, h=800, limit_tuple=(None, None)):
    # Initialize lists for scores and metrics
    scores = []
    metrics = []

    # Populate the lists with the provided score arrays and titles
    for score_array, title in score_arrays_with_titles:
        scores.extend(score_array)
        metrics.extend([title] * len(score_array))

    # Create a DataFrame from the scores and metrics
    data = pd.DataFrame({
        y_axis_title: scores,
        x_axis_title: metrics
    })

    # Creating a BoxWhisker plot
    plot = hv.BoxWhisker(data, x_axis_title, y_axis_title) \
                .opts(
                    box_color=x_axis_title, 
                      cmap='Bokeh',  
                      tools=['hover'], 
                      width=w, height=h,  # Adjust sizes as needed
                      show_legend=False) \
                .redim.range(**{y_axis_title: limit_tuple})

    # Display the plot
    show(hv.render(plot))