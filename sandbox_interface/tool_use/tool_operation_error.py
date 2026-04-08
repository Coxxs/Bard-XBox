"""A wrapper exception for any errors encountered during a tool operation.

This exception is used to reconstruct a clear error message for the model.
"""

import contextlib
from typing import Any


@contextlib.contextmanager
def wrap_exception(
    tool_name: str,
    operation_id: str,
    parameters: dict[str, Any],
):
  try:
    yield
  except Exception as e:
    raise ToolOperationError(tool_name, operation_id, parameters) from e


class ToolOperationError(Exception):
  """Wrapper exception for any errors encountered during a tool operation.

  Attributes:
    tool_name: the name of the tool.
    operation_id: the operation id.
    parameters: the dictionary of parameters for the tool operation.
  """

  def __init__(
      self,
      tool_name: str,
      operation_id: str,
      parameters: dict[str, Any],
  ):
    self.tool_name = tool_name
    self.operation_id = operation_id
    self.parameters = parameters

  def __str__(self) -> str:
    return self.create_formatted_error()

  def create_formatted_error(self) -> str:
    args_string = [f"{k}={repr(v)}" for k, v in self.parameters.items()]
    return (
        "Error encountered during"
        f" {self.tool_name}.{self.operation_id}({', '.join(args_string)})\n"
        f"cause: {self.__cause__}"
    )
