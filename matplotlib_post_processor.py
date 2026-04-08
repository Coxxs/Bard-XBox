"""Matplotlib post processor to run after user code is executed."""
import os
import matplotlib
from matplotlib import pyplot as plt
import pandas as pd
import seaborn as sns


SHADES_OF_BARD_BLUE = [
    "#0b57d0",
    "#2368d5",
    "#3c79d9",
    "#5489de",
    "#6d9ae3",
    "#85abe7",
    "#9dbcec",
    "#b6cdf1",
    "#ceddf6",
    "#e7eefa",
]
BARD_BLUE = SHADES_OF_BARD_BLUE[0]
PYPLOT_PREFIXES = ["plt", "pyplot"]


def code_calls_pyplot(generated_code: str) -> bool:
  """Returns True iff `generated_code` calls pyplot functions."""
  if "matplotlib" in generated_code:
    for prefix in PYPLOT_PREFIXES:
      if "{}.".format(prefix) in generated_code:
        return True
  return False


def code_calls_pandas(generated_code: str) -> bool:
  return (
      "import pandas" in generated_code
      or "from pandas import" in generated_code
  )


def set_pandas_settings() -> None:
  # If pandas is printing out data, it should not be truncated.
  pd.set_option("display.max_rows", None)
  pd.set_option("display.max_columns", None)
  pd.set_option("display.width", None)
  pd.set_option("display.max_colwidth", None)


def get_all_scatter_plot_series(
    ax: plt.Axes,
) -> list[matplotlib.collections.PathCollection]:
  """Returns list of all scatter plot series in `ax`, if any."""
  return [
      collection
      for collection in ax.collections
      if isinstance(collection, matplotlib.collections.PathCollection)
  ]


def get_all_line_plot_series(ax: plt.Axes) -> list[matplotlib.lines.Line2D]:
  """Returns list of all line plot series in `ax`, if any."""

  def line_in_stem_plot(line):
    return any(
        [
            line in container
            for container in ax.containers
            if isinstance(container, matplotlib.container.StemContainer)
        ]
    )

  return [line for line in ax.lines if not line_in_stem_plot(line)]


def get_all_pie_chart_wedges(ax: plt.Axes) -> list[matplotlib.patches.Wedge]:
  """Returns list of all pie chart wedges in `ax`, if any."""
  return [
      wedge
      for wedge in ax.patches
      if isinstance(wedge, matplotlib.patches.Wedge)
  ]


def get_all_bar_containers(
    ax: plt.Axes,
) -> list[matplotlib.container.BarContainer]:
  """Returns list of all bar containers in `ax`, if any."""
  return [
      container
      for container in ax.containers
      if isinstance(container, matplotlib.container.BarContainer)
  ]


def tick_labels_are_all_numbers(axis: matplotlib.axis.Axis) -> bool:
  """True if `axis` has tick labels that all represent numbers.

  Returns False if `axis` has no ticks, as this usually indicates different axis
  behavior compared to having numeric values.

  Args:
    axis: The axis to check for numeric labels

  Returns:
    True if axis has labels that all represent numbers
  """
  if not axis.get_ticklabels():
    return False
  for label in axis.get_ticklabels():
    try:
      # Replacement below is to get Python-valid negative numeric literals.
      float(label.get_text().replace("−", "-"))
    except ValueError:
      return False
  return True


def rotate_xticks(ax: plt.Axes) -> None:
  """Determines how much to rotate x axis labels.

  Use a simple heuristic to determine if we should rotate the x axis labels, and
  by how much.

  Args:
    ax: plt.Axes to rotate x axis labels in.
  """
  # TODO(b/306051059): If the code explicitly sets the rotation, skip this.
  # Don't rotate if the labels are all numbers.
  if tick_labels_are_all_numbers(ax.xaxis):
    return

  labels = ax.get_xticklabels()
  num_x_labels = len(labels)
  max_x_label_length = 0
  for label in labels:
    max_x_label_length = max(max_x_label_length, len(label.get_text()))

  def get_rotation(num_labels, max_label_length):
    if num_labels < 5 and max_label_length < 10:
      if max_label_length < 10:
        return 0
      if max_label_length < 15:
        return 45
      return 90
    if num_labels < 10:
      if max_label_length < 7:
        return 0
      if max_label_length < 15:
        return 45
      return 90
    if num_labels < 15:
      if max_label_length < 4:
        return 0
      if max_label_length < 15:
        return 45
      return 90
    return 90

  rotation = get_rotation(num_x_labels, max_x_label_length)
  if rotation > 0:
    ax.tick_params(axis="x", which="both", rotation=rotation)


def set_font_sizes() -> None:
  """Sets default font sizes for various text types on plots."""
  plt.rcParams["axes.titlesize"] = 14  # Default plot title font size.
  plt.rcParams["axes.labelsize"] = 11  # Default axis label font size.
  plt.rcParams["xtick.labelsize"] = 12  # Default x axis tick font size.
  plt.rcParams["ytick.labelsize"] = 12  # Default y axis tick font size.


def set_color_palette() -> None:
  """Sets Seaborn color palette beginning with Bard Blue.

  Sets color palette to seaborn "colorblind" palette, with the first color
  (which would've been blue) subbed out for Bard Blue.
  """
  bard_blue_colorblind = [BARD_BLUE] + sns.color_palette("colorblind")[1:]
  cmap = matplotlib.colors.ListedColormap(bard_blue_colorblind)
  matplotlib.colormaps.register(
      cmap, name="colorblind with bard blue", force=True
  )
  sns.set_palette(
      "colorblind with bard blue", n_colors=len(bard_blue_colorblind)
  )


def set_matplotlib_settings() -> None:
  """Sets custom matplotlib settings pre-figure generation for better graphs."""
  # Set custom fonts.
  font_filenames = ["GoogleSans-Regular.ttf", "NotoSansCJK-Regular.ttc"]
  for font_filename in font_filenames:
    matplotlib.font_manager.fontManager.addfont(
        "/usr/share/fonts/{}".format(font_filename)
    )
  # Despite the following specifically saying "Noto Sans CJK JP", it actually
  # includes Chinese (simplified and traditional), Japanese and Korean.
  matplotlib.rcParams["font.family"] = ["Google Sans", "Noto Sans CJK JP"]
  set_font_sizes()
  set_color_palette()


def set_color_palette_shades_of_blue(num_items_to_color: int) -> None:
  """Sets the default color palette to shades of blue per go/ICEv2-UX-triage.

  Args:
    num_items_to_color: The amount of objects that will be colored. For low
      numbers, we use palettes with higher contrast.
  """

  def get_shades_of_blue(num_items_to_color):
    match num_items_to_color:
      case 1:
        return [SHADES_OF_BARD_BLUE[0]]
      case 2:
        return [SHADES_OF_BARD_BLUE[0], SHADES_OF_BARD_BLUE[9]]
      case 3:
        return [
            SHADES_OF_BARD_BLUE[0],
            SHADES_OF_BARD_BLUE[4],
            SHADES_OF_BARD_BLUE[9],
        ]
      case 4:
        return [
            SHADES_OF_BARD_BLUE[0],
            SHADES_OF_BARD_BLUE[3],
            SHADES_OF_BARD_BLUE[6],
            SHADES_OF_BARD_BLUE[9],
        ]
      case 5:
        return [
            SHADES_OF_BARD_BLUE[0],
            SHADES_OF_BARD_BLUE[2],
            SHADES_OF_BARD_BLUE[4],
            SHADES_OF_BARD_BLUE[6],
            SHADES_OF_BARD_BLUE[8],
        ]
      case 6:
        return [
            SHADES_OF_BARD_BLUE[0],
            SHADES_OF_BARD_BLUE[2],
            SHADES_OF_BARD_BLUE[4],
            SHADES_OF_BARD_BLUE[6],
            SHADES_OF_BARD_BLUE[8],
            SHADES_OF_BARD_BLUE[9],
        ]
      case 7:
        return [
            SHADES_OF_BARD_BLUE[0],
            SHADES_OF_BARD_BLUE[2],
            SHADES_OF_BARD_BLUE[4],
            SHADES_OF_BARD_BLUE[5],
            SHADES_OF_BARD_BLUE[6],
            SHADES_OF_BARD_BLUE[8],
            SHADES_OF_BARD_BLUE[9],
        ]
      case 8:
        return [
            SHADES_OF_BARD_BLUE[0],
            SHADES_OF_BARD_BLUE[2],
            SHADES_OF_BARD_BLUE[4],
            SHADES_OF_BARD_BLUE[5],
            SHADES_OF_BARD_BLUE[6],
            SHADES_OF_BARD_BLUE[7],
            SHADES_OF_BARD_BLUE[8],
            SHADES_OF_BARD_BLUE[9],
        ]
      case 9:
        return [
            SHADES_OF_BARD_BLUE[0],
            SHADES_OF_BARD_BLUE[2],
            SHADES_OF_BARD_BLUE[3],
            SHADES_OF_BARD_BLUE[4],
            SHADES_OF_BARD_BLUE[5],
            SHADES_OF_BARD_BLUE[6],
            SHADES_OF_BARD_BLUE[7],
            SHADES_OF_BARD_BLUE[8],
            SHADES_OF_BARD_BLUE[9],
        ]
      case _:
        return SHADES_OF_BARD_BLUE

  cmap = matplotlib.colors.ListedColormap(
      get_shades_of_blue(num_items_to_color)
  )
  matplotlib.colormaps.register(cmap, name="shades of bard blue", force=True)
  sns.set_palette(
      "shades of bard blue",
      n_colors=len(get_shades_of_blue(num_items_to_color)),
  )


def update_figure_settings() -> None:
  """Sets custom matplotlib settings on generated figures for better graphs."""
  try:
    plt.tight_layout()
    for i in plt.get_fignums():
      fig = plt.figure(i)
      for ax in fig.axes:
        # Remove top & right borders.
        ax.spines[["right", "top"]].set_visible(False)
        rotate_xticks(ax)
        # Set scatter plot transparency.
        for series in get_all_scatter_plot_series(ax):
          series.set_alpha(0.7)
  except Exception:  # pylint: disable=broad-exception-caught
    pass


def close_all_figures():
  """Clears and closes all open matplotlib figures."""
  for i in plt.get_fignums():
    fig = plt.figure(i)
    fig.clear()
    plt.close(fig)


def reset_matplotlib_state():
  """Resets matplotlib defaults and closes all figures."""
  matplotlib.rcdefaults()
  close_all_figures()


def save_images(current_time: float) -> None:
  """Saves Matplotlib figures previously generated.

  Saves all figures generated by Matplotlib as PNG images.

  Args:
    current_time: Current timestamp, to ensure unique filenames across turns.
  """
  # Check for any open matplotlib figures. If any exist, print them to file in
  # the output dir.
  for i in plt.get_fignums():
    fig = plt.figure(i)
    # Skip the figure has a special tag that marks its been saved, don't save it
    # again.
    if hasattr(fig, "saved_in_vm"):
      print("has vm saved")
      continue
    fig_path = os.path.join(
        ".",
        # We need this filename to be unique for all images in this turn and
        # all turns in the conversation.
        "code_execution_image_{}_{}.png".format(i, current_time),
    )
    fig.savefig(fig_path, format="png", dpi=200)
