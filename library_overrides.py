"""Overrides of existing library functions to enable custom behavior."""

import time
import altair as alt
from matplotlib import pyplot as plt
import matplotlib_post_processor
import pandas as pd
import vegalite_post_processor


ORIGINAL_MATPLOTLIB_SAVE_FUNCTION = plt.savefig
ORIGINAL_MATPLOTLIB_PIE_FUNCTION = plt.pie
ORIGINAL_PANDAS_DATAFRAME_CORR_FUNCTION = pd.DataFrame.corr
ORIGINAL_ALTAIR_CHART_SAVE = alt.TopLevelMixin.save
ORIGINAL_ALTAIR_CHART_TO_JSON = alt.SchemaBase.to_json


def custom_matplotlib_savefig(*args, **kwargs):
  """Custom override to ensure figures are only saved once."""
  fig = None
  if "fig" in kwargs:
    fig = kwargs["fig"]
  elif len(args) > 1 and isinstance(args[1], plt.Figure):
      # This handles cases where fig is passed as the second positional argument
      # e.g., savefig("filename.png", fig)
    fig = args[1]
  else:
    # The current figure is implicit
    fig = plt.gcf()
  if fig:
    setattr(fig, "saved_in_vm", True)
  ORIGINAL_MATPLOTLIB_SAVE_FUNCTION(*args, **kwargs)


def custom_pie(*args, **kwargs):
  """Custom override of plt.pie() function setting different default colors."""
  try:
    # Updates the default color palette to shades of blue (based on number of
    # wedges). If colors are explicitly passed, they will be honored.
    matplotlib_post_processor.set_color_palette_shades_of_blue(len(args[0]))
    # TODO(b/311406933): Move the 'extract values from code' logic into here.
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  # Call the original plt.pie() function with the same arguments
  return ORIGINAL_MATPLOTLIB_PIE_FUNCTION(*args, **kwargs)


def custom_dataframe_corr(*args, numeric_only=True, **kwargs):
  """Changes default value of numeric_only in pd.DataFrame.corr to True."""
  return ORIGINAL_PANDAS_DATAFRAME_CORR_FUNCTION(
      *args, numeric_only=numeric_only, **kwargs
  )


def custom_altair_chart_save(*args, **kwargs):
  """Adds unique prefix to saved chart filenames and calls post-processing."""
  if len(args) > 1 and isinstance(args[1], str):
    # This will only not happen if `args` only contains self (in which case
    # the ORIGINAL_ALTAIR_CHART_SAVE call below will fail), or if args[1] is a
    # file pointer, in which case we can't change the filename.
    # If the filename does not have a .json extension, we add it. We do not
    # support saving any other file type from altair.
    filename = args[1]
    filename_pieces = filename.rsplit(".", 1)
    if len(filename_pieces) == 1:
      filename = "{}.json".format(filename)
    if len(filename_pieces) == 2:
      if filename_pieces[1] != "json":
        filename = "{}.json".format(filename_pieces[0])
    unique_filename = "vegalite_{}_{}".format(time.time(), filename)
    args = (args[0], unique_filename, *args[2:])
  try:
    vegalite_post_processor.post_process_chart(args[0])
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  # Monkeypatch iteritems for pandas 2.0+ compatibility with older tools
  if not hasattr(pd.Series, "iteritems"):
    pd.Series.iteritems = pd.Series.items
  ORIGINAL_ALTAIR_CHART_SAVE(*args, **kwargs)


def custom_altair_chart_show(*args, **kwargs):  # pylint: disable=unused-argument
  """Ignores args and calls our custom chart.save()."""
  # args[0] is self. Filename will be prepended with the vegalite prefix.
  custom_altair_chart_save(args[0], ".json")


def custom_altair_chart_display(*args, **kwargs):  # pylint: disable=unused-argument
  """Ignores call to `display()`."""
  return


def custom_altair_chart_to_json(*args, **kwargs):
  """Calls post-processing before returning json string."""
  try:
    vegalite_post_processor.post_process_chart(args[0])
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  return ORIGINAL_ALTAIR_CHART_TO_JSON(*args, **kwargs)


def set_library_overrides():
  """Override library functions to implement custom behavior.

  Note that these are not the only monkey patches, as py_interpreter overrides
  plt.show() as it requires local variables accessible there.
  """
  plt.pie = custom_pie
  plt.savefig = custom_matplotlib_savefig
  pd.DataFrame.corr = custom_dataframe_corr
  alt.TopLevelMixin.display = custom_altair_chart_display
  alt.TopLevelMixin.save = custom_altair_chart_save
  alt.TopLevelMixin.show = custom_altair_chart_show
  alt.SchemaBase.to_json = custom_altair_chart_to_json
