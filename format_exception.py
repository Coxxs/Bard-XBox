"""Formats and sanitizes exceptions raised by Xbox."""

from collections.abc import Sequence
import os
import traceback


def _stack_frame_is_in_google_code(frame, internal_file_names: Sequence[str]):
  # This is the root "file name" for blaze-built python executables.
  magic_name = "<embedded module '_launcher'>"
  internal_files = set({magic_name, __file__}).union(set(internal_file_names))
  return frame.f_code.co_filename in internal_files


def _sanitize_traceback(tb, internal_file_names: Sequence[str]):
  """Redacts frames corresponding to implementation from the stack-trace."""
  if tb is None:
    return tb
  tb_retained = tb
  while tb_retained is not None:
    tb_prospect = tb_retained.tb_next
    while tb_prospect and _stack_frame_is_in_google_code(
        tb_prospect.tb_frame, internal_file_names
    ):
      tb_prospect = tb_prospect.tb_next
    tb_retained.tb_next = tb_prospect
    tb_retained = tb_prospect
  return (
      tb
      if not _stack_frame_is_in_google_code(tb.tb_frame, internal_file_names)
      else tb.tb_next
  )


def format_exception(e: Exception, internal_file_names: Sequence[str]) -> str:
  """Formats an exception redacting file-locations from the stack-trace.

  Example stack-trace:

  Args:
    e: The exception to print.
    internal_file_names: Hides frames in the stack-trace that originate from
      these files.

  Returns:
    The formatted stack-trace.
  """
  tb = _sanitize_traceback(e.__traceback__, internal_file_names)
  frames = traceback.extract_tb(tb)
  # Only keeps the file-name and removes the directory info from these frames.
  for f in frames:
    f.filename = os.path.basename(f.filename)
  starter_msg = "Traceback (most recent call last):\n"
  formatted_frames: list[str] = traceback.format_list(frames)
  actual_error_msg: list[str] = traceback.format_exception(e, limit=0)
  # Order is important
  stack_trace = [starter_msg] + formatted_frames + actual_error_msg
  return "".join(stack_trace)
