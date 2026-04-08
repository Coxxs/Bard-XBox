"""Writes json for use in Google Charts-based interactive vizualization."""

import collections
import datetime
import json
import math
import re
from typing import Any

import matplotlib
from matplotlib import pyplot as plt
import matplotlib_post_processor
import numpy as np
import pandas as pd


MAX_CHART_WIDTH = 680
MAX_CHART_HEIGHT = 500
MAX_DATA_POINTS = 4000  # Don't write json for plots exceeding this many points.
LINE_PLOT_VISIBLE_POINTS_CUTOFF = 20
INTERACTIVE_VISUALIZATION_ALLOWLIST = (
    matplotlib.axis.XAxis,
    matplotlib.axis.YAxis,
    matplotlib.spines.Spine,  # Part of axes.
    matplotlib.legend.Legend,
    matplotlib.text.Text,
    matplotlib.patches.Rectangle,
    matplotlib.collections.PathCollection,
    matplotlib.lines.Line2D,
    matplotlib.patches.Wedge,
)
PLOT_TYPE_BAR_CHART = "BarChart"
PLOT_TYPE_COLUMN_CHART = "ColumnChart"


def axis_has_datetimes(axis: matplotlib.axis.Axis) -> bool:
  """Returns True iff `axis` contains datetime values."""
  if isinstance(axis.get_units(), datetime.tzinfo):
    return True
  # In some instances (unclear exactly when), the following check will be the
  # indicator that `axis` has datetime units. In this case, `axis.get_units()`
  # returns None (even though `axis.has_units()` returns True due to
  # `axis.converter` not being None).
  if isinstance(axis.converter, matplotlib.dates._SwitchableDateConverter):  # pylint: disable=protected-access
    return True
  return False


def axis_has_continuous_units(axis: matplotlib.axis.Axis) -> bool:
  """Returns True iff `axis` has continuous rather than categorical units.

  Numbers and datetimes are the only continuous units we are currently
  handling.

  Args:
    axis: The axis to check for continuous units.
  """
  return matplotlib_post_processor.tick_labels_are_all_numbers(
      axis
  ) or axis_has_datetimes(axis)


def format_value_for_json(value: Any, allow_categorical: bool = True) -> Any:
  """Returns typed value in a form that can be outputted in JSON.

  Args:
    value: The typed value to be formatted.
    allow_categorical: Allow `value` to be a categorical value. If False, will
      raise error given a string that does not contain a number or datetime.

  Returns:
    JSON-safe formatted version of `value`.
  """
  if isinstance(value, pd.Timestamp) or isinstance(value, datetime.datetime):
    return "Date({})".format(int(value.timestamp() * 1000))
  # Numpy int64s are not serializable by json library. (Numpy float64s are.)
  if isinstance(value, np.int64):
    return int(value)
  if isinstance(value, float):
    if value == int(value):
      return int(value)
  if not allow_categorical and value is not None:
    # The following will raise an error if `value` is not a number, or a string
    # containing one. (Datetimes have already been handled above).
    return float(value)
  return value


def get_header_for_data_table(
    x_axis: matplotlib.axis.Axis,
    y_axis: matplotlib.axis.Axis,
    series_labels: list[str],
) -> list[Any]:
  """Returns header for DataTable representing multiple series.

  Args:
    x_axis: X axis of graph with series.
    y_axis: Y axis of graph with series.
    series_labels: List of labels of all series.

  Returns:
    Header for DataTable representing series.
  """
  if axis_has_datetimes(x_axis):
    x_axis_column = {"type": "date", "label": x_axis.get_label_text()}
  else:
    x_axis_column = x_axis.get_label_text()
  header = [x_axis_column]

  for series_label in series_labels:
    if axis_has_datetimes(y_axis):
      series_column = {"type": "date", "label": series_label}
    else:
      series_column = series_label
    header.append(series_column)

  return header


def add_series_to_multiple_ys_per_x_map(
    x_data: list[Any],
    y_data: list[Any],
    series_ind: int,
    num_series: int,
    x_to_all_ys: dict[Any, Any],
    must_be_function: bool,
) -> None:
  """Adds values from single series to mapping of x-values to all y-values.

  This function is called if "data" table values are collapsed by unique
  x-values.

  Args:
    x_data: x values in series.
    y_data: y values in series (corresponding to `x_data`).
    series_ind: Index (in list of all series) of this series.
    num_series: Total number of series represented in DataTable.
    x_to_all_ys: X values mapped to list of y values from all series. This dict
      populated by this function.
    must_be_function: If True, this will raise an error if there are multiple y
      values for the same x value in a single series.
  """
  # Each call of this function adds all values from a single series to
  # `x_to_all_ys`.
  # After this function is called with all values from all series, `x_to_all_ys`
  # will map each possible x-value to a list of all y-values corresponding to
  # said x-value. Said list contains None values if a series has no y-value for
  # an x-value; thus, each list will have exactly `num_series` elements, and
  # y-values from a given series will always share the same index in each list.
  for x, y in zip(x_data, y_data):
    if isinstance(x, float) and math.isnan(x):
      continue
    if isinstance(y, float) and math.isnan(y):
      continue
    if x not in x_to_all_ys:
      x_to_all_ys[x] = [None] * num_series
    existing_value = x_to_all_ys[x][series_ind]
    if not existing_value:  # First time we've seen `x` in this series.
      x_to_all_ys[x][series_ind] = y
    else:
      if must_be_function:
        raise ValueError(
            "Multiple y-values found for the same x-value in a series where "
            "this can't be rendered correctly."
        )
      if isinstance(existing_value, list):
        # In this case, we've already seen multiple y-values for `x` in this
        # series, so add the latest to the existing list.
        existing_value.append(y)
      else:
        # In this case, `y` is the second y-value we've seen for `x` in this
        # series, so combine the two into a list.
        x_to_all_ys[x][series_ind] = [existing_value, y]


def add_series_to_one_y_per_x_map(
    x_data: list[Any],
    y_data: list[Any],
    series_ind: int,
    num_series: int,
    all_xs: list[Any],
    all_y_rows: list[Any],
) -> None:
  """Adds values from single series to mapping of x-values to y-values.

  This function is called if "data" table rows will each contain one x-value and
  one y-value.

  Args:
    x_data: x values in series.
    y_data: y values in series (corresponding to `x_data`).
    series_ind: Index (in list of all series) of this series.
    num_series: Total number of series represented in DataTable.
    all_xs: All x-values in all series.
    all_y_rows: All y-value lists corresponding to values in `all_xs`. Each list
      contains a single y-value from one series, and None for all other values.
  """
  for x, y in zip(x_data, y_data):
    if isinstance(x, float) and math.isnan(x):
      continue
    if isinstance(y, float) and math.isnan(y):
      continue
    y_row = [None] * num_series
    y_row[series_ind] = y
    all_xs.append(x)
    all_y_rows.append(y_row)


def format_as_datatable_rows(all_xs_and_y_rows: Any) -> list[list[Any]]:
  """Format mapping of x-to-all-y values as rows for DataTable.

  This also handles any lists created in add_series_to_multiple_ys_per_x_map()
  for multiple y-values corresponding to a single x-value in a single series.

  Args:
    all_xs_and_y_rows: X values paired with row of y values from all series,
      either as dict_items or as zip(list of x values, list of y value rows).

  Returns:
    `all_xs_and_y_rows` formatted as list of rows in DataTable.
  """
  rows = []
  for x_value, all_y_values in all_xs_and_y_rows:
    formatted_x = format_value_for_json(x_value)
    row = [formatted_x]
    for series_ind, y_value in enumerate(all_y_values):
      if isinstance(y_value, list):
        # If there were multiple y-values for the same x-value in a single
        # series, each of these y-values gets its own uncollapsed row.
        for single_y_value in y_value:
          single_y_row = [formatted_x] + [None] * len(all_y_values)
          # Google Chart can't handle categorical values on the y-axis, hence
          # allow_categorical=False.
          single_y_row[series_ind + 1] = format_value_for_json(
              single_y_value, allow_categorical=False
          )
          rows.append(single_y_row)
        row.append(None)  # Already accounted for y-values for this series.
      else:
        # This series had just one y-value for `x_value`.
        # Google Chart can't handle categorical values on the y-axis, hence
        # allow_categorical=False.
        row.append(format_value_for_json(y_value, allow_categorical=False))
    rows.append(row)
  return rows


def get_num_data_points(data: list[list[Any]]) -> int:
  """Returns number of data points in `data`."""
  return sum(len([y for y in row[1:] if y is not None]) for row in data[1:])


def check_num_data_points_valid(data: list[list[Any]]) -> None:
  """Raises error if number of data points in `data` is invalid.

  This could be due to the total number of points exceeding the maximum, or any
  individual series lacking any points.

  Args:
    data: The DataTable to check for valid numbers of points..
  """
  num_points = get_num_data_points(data)
  if num_points > MAX_DATA_POINTS:
    raise ValueError(
        "{} data points found which exceeds maximum allowed of {}.".format(
            num_points, MAX_DATA_POINTS
        )
    )
  # Check if any individual series has no y-values (i.e. no points).
  # This also catches if there are no data points at all.
  for series_ind in range(1, len(data[0])):
    if not [row[series_ind] for row in data[1:] if row[series_ind] is not None]:
      raise ValueError("Series found with no data points.")


def is_label_valid(label: str) -> bool:
  """Labels are invalid if they are empty or has a matplotlib-internal label."""
  # Casting to bool keeps pytype happy.
  return bool(label and not label.startswith("_"))


def get_data_for_scatter_plot_series(
    ax: plt.Axes,
    all_series: list[matplotlib.collections.PathCollection],
) -> list[list[Any]]:
  """Returns DataTable representing all scatter plot series in `all_series`.

  Args:
    ax: Axes containing all scatter plot series.
    all_series: Non-empty list of scatter plot series to represent data of.

  Returns:
    List representing all scatter plot series in `all_series` as DataTable.
  """
  series_labels = [
      series.get_label() if is_label_valid(series.get_label()) else ""
      for series in all_series
  ]
  data = [get_header_for_data_table(ax.xaxis, ax.yaxis, series_labels)]

  # Map x-values to rows of corresponding y-values in each series, then format
  # as DataTable rows.
  x_to_all_ys = collections.OrderedDict()
  for series_ind, series in enumerate(all_series):
    x_data = [
        convert_coordinate_to_type(point[0], ax.xaxis)
        for point in series.get_offsets().data
    ]
    y_data = [
        convert_coordinate_to_type(point[1], ax.yaxis)
        for point in series.get_offsets().data
    ]
    # Google Chart can only properly render any series with categorical values
    # if it is a function (every x-value has at most one y-value).
    must_be_function = not axis_has_continuous_units(ax.xaxis)
    add_series_to_multiple_ys_per_x_map(
        x_data,
        y_data,
        series_ind,
        len(all_series),
        x_to_all_ys,
        must_be_function,
    )
  data.extend(format_as_datatable_rows(x_to_all_ys.items()))

  return data


def merge_data_tables(
    data1: list[list[Any]], data2: list[list[Any]], collapse_by_x: bool = False
) -> list[list[Any]]:
  """Returns two data tables merged into a single table with all series.

  Given two data tables with headers ['x axis', 'y series 1'...'y series n'] and
  ['x axis', 'z series 1'...'z series m'], returns merged table with header
  ['x axis', 'y series 1'...'y series n', 'z series 1'...'z series m'].
  If `collapse_by_x` is True and any rows between data1 & data2 share x-values,
  the y-values of these rows are combined; otherwise, each data table's rows
  have None values added for the other table's series and are concatenated.

  For example, given the following rows in two tables:
    data1[1] = [x1, y11, y12, y12]
    data1[2] = [x2, y21, y22, y23]
    data2[1] = [x1, z11, z12]
  If `collapse_by_x` is True, the merged table will contain the following rows:
    [x1, y11, y12, y13, z11, z12]
    [x2, y22, y22, y23, None, None]
  Otherwise, the merged table will contain the following rows:
    [x1, y11, y12, y13, None, None]
    [x2, y22, y22, y23, None, None]
    [x1, None, None, None, z11, z12]

  Args:
    data1: First data table to be merged.
    data2: Second data table to be merged.
    collapse_by_x: If true, for any points from data2 that share x-values with
      data1, append y-values to rows from data1 instead of adding new rows.

  Returns:
    Merged form of data1 and data2.
  """
  merged_data = []
  # Merge headers.
  # data2[0][0] is the x axis label which is already at data1[0][0], so we use
  # the slice data2[0][1:] to exclude it.
  merged_data.append(data1[0] + data2[0][1:])

  num_series1 = len(data1[0]) - 1  # - 1 because data[0][0] is the x axis label.
  num_series2 = len(data2[0]) - 1

  if collapse_by_x:
    # Map rows in `data2` by x-value to remainder of row (all y-values).
    # This assumes data2 is fully collapsed, meaning each row has a unique
    # x-value (this requires each series in data2 to be a function).
    data2_keyed_by_x = collections.OrderedDict()
    for row2 in data2[1:]:  # Skip header.
      data2_keyed_by_x[row2[0]] = row2[1:]

    # For each non-header row in data1, if data2 has points with the same
    # x-value, append data2's corresponding y-values to the row. Otherwise,
    # append "None" values for each series from data2.
    # Note this means x values will first appear in the order they appeared in
    # data1, not data2.
    for row1 in data1[1:]:
      x1 = row1[0]
      if x1 in data2_keyed_by_x:
        y_row2 = data2_keyed_by_x[x1]
        # Ensure we don't add another row from data2 with this x-value.
        data2_keyed_by_x.pop(x1, None)
      else:
        y_row2 = [None] * num_series2
      merged_row = row1 + y_row2
      merged_data.append(merged_row)
    # Add any remaining data2 rows with "None" values for data1's series
    # columns.
    for x2, y_row2 in data2_keyed_by_x.items():
      merged_row = [x2] + [None] * num_series1 + y_row2
      merged_data.append(merged_row)
  else:
    # Add data1 rows with "None" values for data2's series columns.
    for row1 in data1[1:]:
      merged_row = row1 + [None] * num_series2
      merged_data.append(merged_row)
    # Add data2 rows with "None" values for data1's series columns.
    for row2 in data2[1:]:
      merged_row = [row2[0]] + [None] * num_series1 + row2[1:]
      merged_data.append(merged_row)
  return merged_data


def get_properties_for_scatter_plot_series(
    ax: plt.Axes,
    code: str,
    all_series: list[matplotlib.collections.PathCollection],
    all_line_plot_series: list[matplotlib.lines.Line2D],
) -> dict[str, Any]:
  """Gets properties for all scatter plot series from `all_series`.

  Args:
    ax: Axes containing all scatter plot series.
    code: Code executed to create scatter plot series.
    all_series: List of scatter plot series as PathCollections.
    all_line_plot_series: List of line plot series in same Axes as scatter plot
      series, if any.

  Returns:
    Dict containing properties for `all_series`.
  """
  properties = get_default_plot_properties(ax, code)
  options = properties["options"]

  if all_line_plot_series:
    properties["plot_type"] = "ComboChart"

    scatter_data = get_data_for_scatter_plot_series(ax, all_series)
    line_data = get_data_for_line_plot_series(ax, all_line_plot_series)
    # If these charts have categorical x-values, we can be sure all their series
    # are functions (if not, one of the previous two calls would've crashed);
    # thus merge_data_tables() is safe even if collapse_by_x is True.
    collapse_by_x = not axis_has_continuous_units(ax.xaxis)
    properties["data"] = merge_data_tables(
        scatter_data, line_data, collapse_by_x=collapse_by_x
    )

    options["seriesType"] = "scatter"  # pytype: disable=unsupported-operands
    line_series_indices = range(
        len(all_series), len(all_series) + len(all_line_plot_series)
    )
    options["series"] = {ind: {"type": "line"} for ind in line_series_indices}  # pytype: disable=unsupported-operands
  else:  # Normal scatter plot behavior without additional line plots.
    properties["plot_type"] = "ScatterChart"
    properties["data"] = get_data_for_scatter_plot_series(ax, all_series)

  scatter_colors = [
      matplotlib.colors.to_hex(series.get_facecolor()) for series in all_series
  ]
  line_colors = [
      matplotlib.colors.to_hex(series.get_color())
      for series in all_line_plot_series
  ]
  options["colors"] = scatter_colors + line_colors  # pytype: disable=unsupported-operands

  maybe_disable_legend(all_series, properties)
  maybe_format_integers(properties)

  return properties


def get_data_for_line_plot_series(
    ax: plt.Axes,
    all_series: list[matplotlib.lines.Line2D],
) -> list[list[Any]]:
  """Returns DataTable representing all line plot series in `all_series`.

  Args:
    ax: Axes containing all scatter plot series.
    all_series: Non-empty list of line plot series to represent data of.

  Returns:
    List representing all line plot series in `all_series` DataTable.
  """
  series_labels = [
      series.get_label() if is_label_valid(series.get_label()) else ""
      for series in all_series
  ]
  data = [get_header_for_data_table(ax.xaxis, ax.yaxis, series_labels)]
  # Map x-values to rows of corresponding y-values in each series, then format
  # as DataTable rows.
  if axis_has_continuous_units(ax.xaxis):
    # If we have continuous x-values, each row will contain only one x-value and
    # one y-value, with None for the y-values of other series.
    # This is done to preserve data order, which affects line plots.
    all_xs = []
    all_y_rows = []
    for series_ind, series in enumerate(all_series):
      # get_{x,y}data() returns typed values, so we don't call
      # convert_coordinate_to_type().
      add_series_to_one_y_per_x_map(
          series.get_xdata(),
          series.get_ydata(),
          series_ind,
          len(all_series),
          all_xs,
          all_y_rows,
      )
    data.extend(format_as_datatable_rows(zip(all_xs, all_y_rows)))
  else:
    # If we have categorical (i.e. discrete and not clearly orderable) x-values,
    # each row maps a single x-value to a list of corresponding y-values for
    # each series.
    # Each series must be a function (i.e. each x-value can have at most one
    # y-value per series). Otherwise, each row cannot have a unique x-value and
    # Google Chart will necessarily render multiple ticks with the same value.
    x_to_all_ys = collections.OrderedDict()
    for series_ind, series in enumerate(all_series):
      # get_{x,y}data() returns typed values, so we don't call
      # convert_coordinate_to_type().
      add_series_to_multiple_ys_per_x_map(
          series.get_xdata(),
          series.get_ydata(),
          series_ind,
          len(all_series),
          x_to_all_ys,
          True,  # Each series must be a function.
      )
    data.extend(format_as_datatable_rows(x_to_all_ys.items()))
  return data


def get_properties_for_line_plot_series(
    ax: plt.Axes,
    code: str,
    all_series: list[matplotlib.lines.Line2D],
) -> dict[str, Any]:
  """Gets properties for all line plot series from `all_series`.

  Args:
    ax: Axes containing all line plot series.
    code: Code executed to create line plot series.
    all_series: List of line plot series as Line2Ds.

  Returns:
    Dict containing properties for `all_series`.
  """
  properties = get_default_plot_properties(ax, code)
  properties["plot_type"] = "LineChart"
  properties["data"] = get_data_for_line_plot_series(ax, all_series)
  properties["options"]["colors"] = [  # pytype: disable=unsupported-operands
      matplotlib.colors.to_hex(series.get_color()) for series in all_series
  ]
  properties["options"][
      "interpolateNulls"
  ] = 1  # pytype: disable=unsupported-operands
  if get_num_data_points(properties["data"]) <= LINE_PLOT_VISIBLE_POINTS_CUTOFF:
    properties["options"][
        "pointsVisible"
    ] = 1  # pytype: disable=unsupported-operands
  maybe_disable_legend(all_series, properties)
  maybe_format_integers(properties)
  return properties


def get_data_for_pie_chart(
    ax: plt.Axes,
    wedges: list[matplotlib.patches.Wedge],
    code: str,
    code_globals: dict[str, Any],
) -> list[list[Any]]:
  """Returns DataTable representing all the data in the pie chart.

  Pie charts in matplotlib don't store the raw data used to make the pie chart.
  Instead, they contain wedges, which store angles and labels. All text shown on
  the pie chart is also stored in ax.texts. These texts should always be the
  labels and the values, but don't have to be.

  We try to get the absolute values from the variable used in the execute code.
  If that doesn't work, we try to use the values in the axes texts. Otherwise,
  we use the more reliable but more limited wedge data.

  Args:
    ax: The Axes holding all the text.
    wedges: The components of the pie chart figure.
    code: Code used to generate the pie chart.
    code_globals: The globals dict used when `code` was executed.

  Returns:
    List representing all labels and values in the pie chart.
  """

  # Tries to Convert each string in `possible_numbers` to a number, if possible.
  # Only allow commas, a decimal point, and a trailing %. i.e. strings with $
  # are not considered numbers.
  #
  # If all elements in `possible_numbers` are numbers, we return them as a list
  # of numbers with any commas removed. Otherwise, we return an empty list.
  #
  # Note that we are more comfortable with false negatives than false positive
  # because a false negative will just result in using percentages from the
  # pie chart's wedge objects.
  def maybe_convert_all_values_to_numbers(possible_numbers):
    values_as_numbers = []
    for possible_number in possible_numbers:
      if re.search(r"^(\d+|\d{1,3}(,\d{3})*)(\.\d+)?%?$", possible_number):
        values_as_numbers.append(
            float(possible_number.replace(",", "").replace("%", ""))
        )
      else:
        return []
    return values_as_numbers

  # Inspects the executed code for a variable that likely contains the values
  # in the pie graph. To be extra cautious, we convert them to percentages and
  # compare them to the (authoritative) percentages in the wedge objects.
  # This should allow us to get absolute values, even when the matplotlib
  # figure is not aware of them.
  def get_pie_values_from_code(code, values_from_wedge, code_globals):
    matches = re.findall(r"plt\.pie\(\s*(\S+),", code)
    # We should only have one variable name and it should exist in globals().
    if len(matches) != 1:
      return []
    pie_values = []
    if matches[0] in code_globals:
      pie_values = code_globals[matches[0]]
    else:
      # Check if the match was something like data[values].
      list_or_dict_match = re.search(r"(\S+)\[(\S+)\]", matches[0])
      if list_or_dict_match:
        object_name = list_or_dict_match.group(1)
        if object_name not in code_globals:
          return []
        key = list_or_dict_match.group(2)
        if key.isdigit():
          key = int(key)
          if (
              isinstance(code_globals[object_name], list)
              and len(code_globals[object_name]) > key
          ):
            pie_values = code_globals[object_name][key]
        else:
          # If the key has quotation marks, remove them.
          if (key.startswith('"') and key.endswith('"')) or (
              key.startswith("'") and key.endswith("'")
          ):
            key = key[1:-1]
          if key in code_globals[object_name]:
            pie_values = code_globals[object_name][key]
    # The rest of the function is used to determine if we should use pie_values.
    # Check that the values are all numbers.
    if not pie_values:
      return []
    if not all(isinstance(val, (int, float, np.int64)) for val in pie_values):
      return []
    # Check that we have the same amount of values and wedges.
    if len(pie_values) != len(values_from_wedge):
      return []
    # Check that the values correspond to the percentages in the wedges. We
    # allow for some rounding error.
    percentages = [val * 100.0 / sum(pie_values) for val in pie_values]
    if np.allclose(percentages, values_from_wedge, atol=1):
      return pie_values
    else:
      return []

  # A wedge doesn't contain the value, but it does contain angles. Those angles
  # can be used to calculate the percentage of the pie given to the wedge.
  def get_percentage_from_wedge(wedge):
    return round((wedge.theta2 - wedge.theta1) / 360.0 * 100, 3)

  labels_from_wedge = [wedge.get_label() for wedge in wedges]
  values_from_wedge = [get_percentage_from_wedge(wedge) for wedge in wedges]

  values_from_code = get_pie_values_from_code(
      code, values_from_wedge, code_globals
  )

  ax_texts = [text.get_text() for text in ax.texts]
  labels_from_ax = ax_texts[::2]
  values_from_ax = maybe_convert_all_values_to_numbers(ax_texts[1::2])

  # Wedges are an authority for pie charts in matplotlib, but the text in the
  # axes represents what the user wanted to display. So, if we can verify that
  # the axes texts have the right labels (according to the wedges) and have
  # numeric values, then we will use those labels and values. Otherwise, we use
  # the data from the wedges which is reliable but only provides percentages.
  should_use_ax_texts = (
      values_from_ax
      and labels_from_ax == labels_from_wedge
      and len(labels_from_ax) == len(values_from_ax)
  )

  data = [["Category", "Value"]]
  if values_from_code:
    data.extend([list(x) for x in zip(labels_from_wedge, values_from_code)])
  elif should_use_ax_texts:
    data.extend([list(x) for x in zip(labels_from_wedge, values_from_ax)])
  else:
    data.extend([list(x) for x in zip(labels_from_wedge, values_from_wedge)])

  return data


def get_properties_for_pie_chart(
    ax: plt.Axes,
    code: str,
    wedges: list[matplotlib.patches.Wedge],
    code_globals: dict[str, Any],
) -> dict[str, Any]:
  """Gets properties for pie chart represented in `wedges`.

  Args:
    ax: Axes containing pie chart.
    code: Code executed to create pie chart.
    wedges: List of pie chart wedges.
    code_globals: The globals dict used when `code` was executed.

  Returns:
    Dict containing properties for `wedges`.
  """
  properties = get_default_plot_properties(
      ax, code, include_axes_properties=False
  )
  properties["plot_type"] = "PieChart"
  properties["data"] = get_data_for_pie_chart(ax, wedges, code, code_globals)
  properties["options"]["colors"] = [  # pytype: disable=unsupported-operands
      matplotlib.colors.to_hex(wedge.get_facecolor()) for wedge in wedges
  ]
  properties["options"]["pieSliceTextStyle"] = {"color": "#1F1F1F"}  # pytype: disable=unsupported-operands
  maybe_disable_legend_for_pie_chart(wedges, properties)
  return properties


def convert_coordinate_to_type(
    coordinate: float, axis: matplotlib.axis.Axis
) -> Any:
  """Converts a numeric coordinate in a plot to a typed value if possible.

  Based on metadata in the axis the coordinate is on, converts datetimes, and
  attempts to match non-numeric units to tick labels.

  Args:
    coordinate: The coordinate to be converted.
    axis: The axis the coordinate measures.

  Returns:
    Typed value converted from `coordinate`.
  """
  # If axis has datetimes, convert and return that.
  if axis_has_datetimes(axis):
    return matplotlib.dates.num2date(coordinate)

  # Try to replace the coordinate with a matching axis tick, if there's one that
  # has the exact same coordinate.
  for tick_label in axis.get_ticklabels():
    if isinstance(axis, matplotlib.axis.YAxis):
      tick_coordinate = tick_label.get_position()[1]
    else:
      tick_coordinate = tick_label.get_position()[0]
    if tick_coordinate == coordinate:
      try:
        if float(tick_label.get_text().replace("−", "-")) == coordinate:
          return coordinate
      except ValueError:
        pass
      return tick_label.get_text()

  # If axis has other numeric units, its coordinate will be sufficient.
  # We do this after matching to ticks in case there are numbers formatted as
  # strings in the original data, in which case their coordinates might not
  # match.
  if matplotlib_post_processor.tick_labels_are_all_numbers(axis):
    return coordinate

  # If we get here, we can't return a coordinate and have failed to match it to
  # a tick label, so we should not output json.
  raise ValueError(
      "Failed to find an axis tick matching coordinate {}.".format(coordinate)
  )


def get_label_and_value_for_bar(
    bar: plt.Rectangle, ax: plt.Axes, is_vertical: bool
) -> tuple[Any, float]:
  """Gets text label and numeric value represented by single bar in bar chart.

  Args:
    bar: Bar in bar chart.
    ax: Axes containing bar chart.
    is_vertical: True if the bar chart is vertical in matplotlib.

  Returns:
    (label, value) derived from `bar`.
  """
  if is_vertical:
    # A vertical bar chart has category labels along the x-axis, and values for
    # those categories along the y-axis.
    x = bar.get_x() + bar.get_width() / 2
    y = bar.get_y() + bar.get_height()
    label = convert_coordinate_to_type(x, ax.xaxis)
    value = convert_coordinate_to_type(y, ax.yaxis)
  else:
    # A horizontal bar chart has category labels along the y-axis, and values
    # for those categories along the x-axis.
    y = bar.get_y() + bar.get_height() / 2
    x = bar.get_x() + bar.get_width()
    label = convert_coordinate_to_type(y, ax.yaxis)
    value = convert_coordinate_to_type(x, ax.xaxis)
  return label, value


def get_data_for_bar_chart_series(
    ax: plt.Axes,
    all_series: list[matplotlib.container.BarContainer],
) -> list[list[Any]]:
  """Returns DataTable representing all bar chart series in `all_series`.

  Args:
    ax: Axes containing the bar chart series to represent.
    all_series: Non-empty list of bar chart series to represent data of. These
      should all be of the same orientation in matplotlib.

  Returns:
    List representing all bar chart series in `all_series` as DataTable.
  """
  series_labels = [get_bar_series_label(series) for series in all_series]
  is_vertical = all_series[0].orientation == "vertical"
  if is_vertical:
    data = [get_header_for_data_table(ax.xaxis, ax.yaxis, series_labels)]
    # Google Chart can only properly render any series with categorical values
    # if it is a function (every x-value has at most one y-value).
    must_be_function = not axis_has_continuous_units(ax.xaxis)
  else:  # Treat x and y axis like they are swapped.
    data = [get_header_for_data_table(ax.yaxis, ax.xaxis, series_labels)]
    must_be_function = not axis_has_continuous_units(ax.yaxis)
  # Map x-values to rows of corresponding y-values in each series, then format
  # as DataTable rows.
  x_to_all_ys = collections.OrderedDict()
  for series_ind, series in enumerate(all_series):
    labels = []
    values = []
    for bar in series:
      label, value = get_label_and_value_for_bar(bar, ax, is_vertical)
      labels.append(label)
      values.append(value)
    add_series_to_multiple_ys_per_x_map(
        labels,
        values,
        series_ind,
        len(all_series),
        x_to_all_ys,
        must_be_function,
    )
  data.extend(format_as_datatable_rows(x_to_all_ys.items()))

  return data


def maybe_swap_bar_chart_properties_axes(
    vertical_in_matplotlib: bool, properties: dict[str, Any]
) -> None:
  """Swaps hAxis and vAxis in bar chart properties if necessary.

  This is necessary if matplotlib rendered a vertical bar chart that we will
  render as horizontal in interactive visualization, or vice versa.

  Args:
    vertical_in_matplotlib: True if series are rendered vertical in matplotlib.
    properties: Populated properties dict for all bar chart series.
  """
  should_swap = False
  if vertical_in_matplotlib and properties["plot_type"] == PLOT_TYPE_BAR_CHART:
    should_swap = True
  if (
      not vertical_in_matplotlib
      and properties["plot_type"] == PLOT_TYPE_COLUMN_CHART
  ):
    should_swap = True

  if should_swap:
    tmp = properties["options"]["hAxis"]
    properties["options"]["hAxis"] = properties["options"]["vAxis"]
    properties["options"]["vAxis"] = tmp


def get_properties_for_bar_chart_series(
    ax: plt.Axes,
    code: str,
    all_series: list[matplotlib.container.BarContainer],
    all_line_plot_series: list[matplotlib.lines.Line2D],
) -> dict[str, Any]:
  """Gets properties for all bar chart series from `all_series`.

  Args:
    ax: Axes containing all bar chart series.
    code: Code executed to create bar chart series.
    all_series: List of bar chart series as BarContainers.
    all_line_plot_series: List of line plot series in same Axes as bar chart
      series, if any.

  Returns:
    Dict containing properties for `all_series`.
  """
  is_vertical = all_series[0].orientation == "vertical"
  if all_line_plot_series and not is_vertical:
    raise ValueError(
        "Horizontal bar charts and line plots in same Axes are not supported."
    )

  properties = get_default_plot_properties(ax, code)
  options = properties["options"]

  if all_line_plot_series:
    properties["plot_type"] = "ComboChart"

    bar_data = get_data_for_bar_chart_series(ax, all_series)
    line_data = get_data_for_line_plot_series(ax, all_line_plot_series)
    # If these charts have categorical x-values, we can be sure all their series
    # are functions (if not, one of the previous two calls would've crashed);
    # thus merge_data_tables() is safe even if collapse_by_x is True.
    collapse_by_x = not axis_has_continuous_units(ax.xaxis)
    properties["data"] = merge_data_tables(
        bar_data, line_data, collapse_by_x=collapse_by_x
    )

    # Bar charts with line plots can only be vertical in Google Chart.
    options["seriesType"] = "bars"  # pytype: disable=unsupported-operands
    line_series_indices = range(
        len(all_series), len(all_series) + len(all_line_plot_series)
    )
    options["series"] = {ind: {"type": "line"} for ind in line_series_indices}  # pytype: disable=unsupported-operands
  else:  # Normal bar chart behavior without additional line plots.
    # In the interactive visualization, render bar charts vertically
    # (i.e. as ColumnChart) if they are histograms, or if all of their category
    # labels are numbers that are not too long.
    is_histogram = any(
        [
            "{}.hist(".format(prefix) in code
            for prefix in matplotlib_post_processor.PYPLOT_PREFIXES
        ]
    )
    if is_vertical:
      category_axis = ax.xaxis
    else:
      category_axis = ax.yaxis
    if is_histogram:
      properties["plot_type"] = PLOT_TYPE_COLUMN_CHART
    elif not matplotlib_post_processor.tick_labels_are_all_numbers(
        category_axis
    ):
      properties["plot_type"] = PLOT_TYPE_BAR_CHART
    elif not all(
        [len(label.get_text()) < 9 for label in category_axis.get_ticklabels()]
    ):
      properties["plot_type"] = PLOT_TYPE_BAR_CHART
    else:
      properties["plot_type"] = PLOT_TYPE_COLUMN_CHART

    properties["data"] = get_data_for_bar_chart_series(ax, all_series)

  bar_colors = [
      matplotlib.colors.to_hex(series[0].get_facecolor())
      for series in all_series
      if series
  ]
  line_colors = [
      matplotlib.colors.to_hex(series.get_color())
      for series in all_line_plot_series
  ]
  options["colors"] = bar_colors + line_colors  # pytype: disable=unsupported-operands

  maybe_swap_bar_chart_properties_axes(is_vertical, properties)
  maybe_disable_legend_for_bar_chart(all_series, properties)
  maybe_format_integers(properties)

  return properties


def set_explicit_tick_properties(
    axis: matplotlib.axis.Axis, axis_properties: dict[str, Any], code: str
) -> None:
  """Set any axis tick-changing properties that were explicitly set in code.

  Checks code for functions setting axis limits and/or specific ticks, and adds
  to `axis_properties` correspondingly. If no such functions are found, does
  nothing.

  Args:
    axis: The axis to get tick properties from.
    axis_properties: Dict of properties about `axis`.
    code: Model-generated code to check for setter.
  """
  if isinstance(axis, matplotlib.axis.XAxis):
    which_axis = "x"
  else:
    which_axis = "y"

  # If axis limits were set explicitly in code, set them in properties.
  # Checks for `set_{x,y}lim()` or `{x,y}lim()` taking an argument in code.
  limits_re = r"\.(set_)?{}lim\([^\)]+".format(which_axis)
  if re.search(limits_re, code):
    min_coordinate, max_coordinate = axis.get_view_interval()
    min_value = format_value_for_json(
        convert_coordinate_to_type(min_coordinate, axis)
    )
    max_value = format_value_for_json(
        convert_coordinate_to_type(max_coordinate, axis)
    )
    axis_properties["viewWindow"] = {"min": min_value, "max": max_value}

  # If axis ticks were set explicitly in code, set them in properties.
  # Checks for `set_{x,y}ticks()` or `{x,y}ticks()`, the latter of which must
  # take either a non-keyword argument or the keyword argument `ticks=`.
  # Note that axis.set_ticks() is another way these could be set and is
  # neglected here, as it's harder to tell which on which axis.
  ticks_re = (
      r"(\.set_{0}ticks\()|(\.{0}ticks\(([^\)=]+(\)|,))|([^\)]*ticks=))".format(
          which_axis
      )
  )
  if re.search(ticks_re, code):
    # It's deliberate that we set "ticks" to an empty list if get_ticklocs()
    # is empty, as that indicates the code explicitly removes ticks.
    axis_properties["ticks"] = []
    for tick_coordinate in axis.get_ticklocs():
      # This should never raise ValueError, as by definition a tick
      # coordinate can be matched to a tick.
      typed_value = convert_coordinate_to_type(tick_coordinate, axis)
      axis_properties["ticks"].append(format_value_for_json(typed_value))


def get_default_plot_properties(
    ax: plt.Axes, code: str, include_axes_properties: bool = True
) -> dict[str, Any]:
  """Gets interactive visualization properties shared by any plot type in `ax`.

  Args:
    ax: The Axes to get properties from.
    code: Code generating plots, to be introspected for properties.
    include_axes_properties: If true, include Axis metadata.

  Returns:
    Dict of default plot properties.
  """
  properties = {"title": ax.get_title()}
  if "fontsize" in ax.title.properties():
    properties["titleTextStyle"] = {
        "fontSize": ax.title.properties()["fontsize"]
    }

  options = {"title": ax.get_title()}

  def get_axis_properties(axis):
    # Create json-convertible properties dict containing axis titles and font
    # sizes derived from matplotlib axis.
    axis_properties = {"title": axis.get_label_text()}
    if "fontsize" in axis.get_label().properties():
      axis_properties["titleTextStyle"] = {
          "fontSize": axis.get_label().properties()["fontsize"]
      }
    if axis.get_ticklabels():
      # We assume here that all ticks have the same label size.
      first_tick = axis.get_ticklabels()[0]
      if "fontsize" in first_tick.properties():
        axis_properties["textStyle"] = {
            "fontSize": first_tick.properties()["fontsize"]
        }
    return axis_properties

  if include_axes_properties:
    options["hAxis"] = get_axis_properties(ax.xaxis)
    set_explicit_tick_properties(ax.xaxis, options["hAxis"], code)

    options["vAxis"] = get_axis_properties(ax.yaxis)
    set_explicit_tick_properties(ax.yaxis, options["vAxis"], code)

  width, height = ax.figure.get_dpi() * ax.figure.get_size_inches()
  # Don't let the chart have bigger dimensions than allowed.
  # Json library can't handle numpy int64, so we cast to ints.
  options["width"] = int(min([width, MAX_CHART_WIDTH]))
  options["height"] = int(min([height, MAX_CHART_HEIGHT]))

  properties["options"] = options
  return properties


def get_bar_series_label(series: matplotlib.container.BarContainer) -> str:
  """Attempts to get label from bar series, either bar chart or histogram.

  Args:
    series: The bar chart series to get the label of.

  Returns:
    The label of `series` if a valid one was found, else empty string.
  """
  if is_label_valid(series.get_label()):  # pytype: disable=wrong-arg-types
    return series.get_label()  # pytype: disable=wrong-arg-types
  # For some reason, with matplotlib histograms, the first rectangle gets
  # the label rather than the BarContainer.
  if series and is_label_valid(series[0].get_label()):
    return series[0].get_label()
  return ""


def maybe_disable_legend(
    all_series: list[Any], properties: dict[str, Any]
) -> None:
  """Conditionally adds option to disable legend in frontend to `properties`.

  If any series in `all_series` have an invalid label, disable the legend.

  Args:
    all_series: List of matplotlib series.
    properties: Dict of json properties derived from `all_series`.
  """
  if not all([is_label_valid(series.get_label()) for series in all_series]):
    properties["options"]["legend"] = "none"


def maybe_disable_legend_for_bar_chart(
    all_series: list[matplotlib.container.BarContainer],
    properties: dict[str, Any],
) -> None:
  """Conditionally adds option to disable legend in frontend to `properties`.

  If any series in `all_series` have an invalid label, disable the legend.

  Args:
    all_series: List of matplotlib series.
    properties: Dict of json properties derived from `all_series`.
  """
  # get_bar_series_label() will return empty string if there is no valid label
  # for the series.
  if not all([get_bar_series_label(series) for series in all_series]):
    properties["options"]["legend"] = "none"


def maybe_disable_legend_for_pie_chart(
    all_wedges: list[matplotlib.patches.Wedge], properties: dict[str, Any]
) -> None:
  """Conditionally adds option to disable legend in frontend to `properties`.

  This is similar to maybe_disable_legend(), but specific to pie charts.

  If all labels in `all_wedges` are empty, the legend is disabled.

  Args:
    all_wedges: List of the wedges in the pie chart.
    properties: Dict of json properties derived from `all_wedges`.
  """
  if all([not wedge.get_label() for wedge in all_wedges]):
    properties["options"]["legend"] = "none"


def maybe_format_integers(properties: dict[str, Any]) -> None:
  """Conditionally disables commas & decimal values on axis ticks & tooltips.

  Goes through `properties` table after generation and, if either axis
  exclusively contains integers less than with 5 digits or less, adds formatting
  option to axis so numbers on ticks and tooltips display without commas and
  have to be integers.

  Args:
    properties: Dict of json properties.
  """

  def all_values_integers_5_or_fewer_digits(values):
    for value in values:
      try:
        int_value = int(value)
        if int_value != float(value) or abs(int_value) >= 100000:
          return False
      except ValueError:
        return False
    return True

  # The independent variable is always in the first column of DataTable, and is
  # along the x-axis for everything except horizontal bar charts.
  if properties["plot_type"] == PLOT_TYPE_BAR_CHART:
    independent_axis_options = properties["options"]["vAxis"]
    dependent_axis_options = properties["options"]["hAxis"]
  else:
    independent_axis_options = properties["options"]["hAxis"]
    dependent_axis_options = properties["options"]["vAxis"]

  data = properties["data"]
  # Collect all values of independent variable and check if they are all
  # integers with 5 or fewer digits.
  independent_values = [row[0] for row in data[1:]]
  if all_values_integers_5_or_fewer_digits(independent_values):
    # Add formatting option to disable commas & force integers in axis ticks.
    independent_axis_options["format"] = "0"

    # Replace any values with 4 or more digits with formatted map version, which
    # ensures that the hover tooltip for this point displays without a comma. We
    # could do this for all values, but doing so for numbers with 3 or fewer
    # digits would needlessly increase the JSON file size.
    for row in data[1:]:
      value = row[0]
      # We know the following int() call won't fail since we've already tried it
      # in all_values_integers_5_or_fewer_digits().
      if abs(int(value)) > 999:
        row[0] = {"v": value, "f": str(value)}

  # Do the same check & formatting for all values of dependent variable.
  dependent_values = []
  num_columns = len(data[0])
  for column_ind in range(1, num_columns):
    dependent_values.extend(
        row[column_ind] for row in data[1:] if row[column_ind] is not None
    )
  if all_values_integers_5_or_fewer_digits(dependent_values):
    dependent_axis_options["format"] = "0"
    for row in data[1:]:
      for column_ind in range(1, num_columns):
        value = row[column_ind]
        if value is not None and abs(int(value)) > 999:
          row[column_ind] = {"v": value, "f": str(value)}


def get_all_property_file_contents(
    current_time: float, code: str, code_globals: dict[str, Any]
) -> dict[str, dict[str, Any]]:
  """Creates unique filename and properties dict contents for all supported plots.

  Properties are used to fill the json used for interactive support using google
  charts, i.e.
  https://developers.google.com/chart/interactive/docs/gallery

  Args:
    current_time: Current timestamp, to ensure unique filenames across turns.
    code: Code generating plots, to be potentially introspected for properties.
    code_globals: The globals dict used when `code` was executed.

  Returns:
    Dict mapping filename to properties dict
  """
  filename_to_properties = {}
  for fig_ind in plt.get_fignums():
    for ax_ind, ax in enumerate(plt.figure(fig_ind).axes):
      # Make sure there's no plot types we don't support in interactive
      # visualization. If there is, don't output any properties json.
      for element in ax.get_children():
        if not isinstance(element, INTERACTIVE_VISUALIZATION_ALLOWLIST):
          return {}

      all_scatter_plot_series = (
          matplotlib_post_processor.get_all_scatter_plot_series(ax)
      )
      all_line_plot_series = matplotlib_post_processor.get_all_line_plot_series(
          ax
      )
      all_pie_chart_wedges = matplotlib_post_processor.get_all_pie_chart_wedges(
          ax
      )
      all_bar_containers = matplotlib_post_processor.get_all_bar_containers(ax)
      all_horizontal_bar_series = [
          series
          for series in all_bar_containers
          if series.orientation == "horizontal"
      ]
      all_vertical_bar_series = [
          series
          for series in all_bar_containers
          if series.orientation == "vertical"
      ]
      # Don't output json if there are Axes with more than one chart type.
      # The exceptions to this are scatter plots + line plots, or vertical bar
      # charts + line plots.
      # None of the following can share an Axes with any other.
      incompatible_chart_types = [
          all_scatter_plot_series,
          all_pie_chart_wedges,
          all_horizontal_bar_series,
          all_vertical_bar_series,
      ]
      if len([chart for chart in incompatible_chart_types if chart]) > 1:
        return {}
      # Line plots also can't be in the same Axes as pie charts or horizontal
      # bar charts.
      if all_line_plot_series:
        if all_pie_chart_wedges or all_horizontal_bar_series:
          return {}

      # Google Chart can't render charts where the dependent variable is
      # categorical (i.e. strings not containing numbers or datetimes).
      if all_horizontal_bar_series:
        dependent_axis = ax.xaxis
      else:
        dependent_axis = ax.yaxis
      # Skip this check for pie charts which lack axes.
      if not all_pie_chart_wedges and not axis_has_continuous_units(
          dependent_axis
      ):
        # This is also checked in format_value_for_json() when formatting each
        # individual dependent value (in case the axis ticks are all numbers but
        # individual values aren't).
        # Raise error rather than return {} to match this other check.
        raise ValueError(
            "Google Chart can't render categorical values on dependent axis."
        )

      # If all tick labels on either axis are numbers, turn off scientific
      # notation and make values absolute rather than relative (which can happen
      # with big numbers).
      if matplotlib_post_processor.tick_labels_are_all_numbers(ax.xaxis):
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
      if matplotlib_post_processor.tick_labels_are_all_numbers(ax.yaxis):
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)

      if all_scatter_plot_series:
        filename = "gcharts__scatter_plot_{}_{}_{}.json".format(
            fig_ind, ax_ind, current_time
        )
        properties = get_properties_for_scatter_plot_series(
            ax, code, all_scatter_plot_series, all_line_plot_series
        )
        check_num_data_points_valid(properties["data"])
        filename_to_properties[filename] = properties

      # We handle horizontal and vertical bar charts separately. A chart with
      # both horizontal and vertical bar charts is already unlikely to have axes
      # that work for both, so it doesn't seem worth the trouble to support.
      if all_horizontal_bar_series:
        filename = "gcharts__barh_chart_{}_{}_{}.json".format(
            fig_ind, ax_ind, current_time
        )
        # We don't support Axes with both horizontal bar charts and line plots,
        # since they have opposing x & y axes.
        properties = get_properties_for_bar_chart_series(
            ax, code, all_horizontal_bar_series, []
        )
        check_num_data_points_valid(properties["data"])
        filename_to_properties[filename] = properties
      # Vertical bar series includes histograms.
      if all_vertical_bar_series:
        filename = "gcharts__bar_chart_{}_{}_{}.json".format(
            fig_ind, ax_ind, current_time
        )
        properties = get_properties_for_bar_chart_series(
            ax, code, all_vertical_bar_series, all_line_plot_series
        )
        check_num_data_points_valid(properties["data"])
        filename_to_properties[filename] = properties

      if all_line_plot_series and not any([
          all_scatter_plot_series,
          all_vertical_bar_series,
      ]):
        # We don't currently support the following functions, which matplotlib
        # uses to draw lines that span the whole chart. Such lines return
        # unusable values for get_{x,y}data().
        ax_line_functions = ["axline", "axhline", "axvline"]
        for prefix in matplotlib_post_processor.PYPLOT_PREFIXES:
          for function in ax_line_functions:
            if "{}.{}(".format(prefix, function) in code:
              return {}
        filename = "gcharts__line_plot_{}_{}_{}.json".format(
            fig_ind, ax_ind, current_time
        )
        properties = get_properties_for_line_plot_series(
            ax, code, all_line_plot_series
        )
        check_num_data_points_valid(properties["data"])
        filename_to_properties[filename] = properties

      if all_pie_chart_wedges:
        # We can't render pie charts wedges with differing radii.
        if len(set(wedge.r for wedge in all_pie_chart_wedges)) > 1:
          return {}
        filename = "gcharts__pie_chart_{}_{}_{}.json".format(
            fig_ind, ax_ind, current_time
        )
        properties = get_properties_for_pie_chart(
            ax, code, all_pie_chart_wedges, code_globals
        )
        check_num_data_points_valid(properties["data"])
        filename_to_properties[filename] = properties

  return filename_to_properties


def maybe_save_plot_properties_json(
    current_time: float, code: str, code_globals: dict[str, Any]
) -> None:
  """Saves JSON of supported plots for use in interactive visualization.

  Based on data needs for google charts, i.e.
  https://developers.google.com/chart/interactive/docs/gallery

  Args:
    current_time: Current timestamp, to ensure unique filenames across turns.
    code: Code generating plots, to be potentially introspected for properties.
    code_globals: The globals dict used when `code` was executed.
  """
  try:
    filename_to_properties = get_all_property_file_contents(
        current_time, code, code_globals
    )
    filename_to_json_str = {
        filename: json.dumps(properties)
        for filename, properties in filename_to_properties.items()
    }
  except Exception:  # pylint: disable=broad-exception-caught
    # If anything goes wrong with extracting properties or serializing json,
    # don't output any files.
    return
  else:
    for filename, json_str in filename_to_json_str.items():
      with open(filename, "w") as f:
        f.write(json_str)
