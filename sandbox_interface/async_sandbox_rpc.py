"""Calls RPCs out of XBox.

This module allows for clients to send messages to / from external services from
inside XBox.

This module is thread-safe.
"""

from collections.abc import Generator
import io
import json
import os
import queue
import socket
import sys
import threading
from typing import Any, Union
import uuid

from . import sandbox_rpc
from . import sandbox_rpc_pb2
from .tool_use import tool_operation_error


# Lock for global initialization of the sandbox_rpc singleton module.
_INIT_LOCK = threading.Lock()
_READER_HANDLE: io.BufferedReader | None = None
_WRITER_HANDLE: io.BufferedWriter | None = None

# Background thread that reads RPC responses received on `_READER_HANDLE`
_READER_THREAD: threading.Thread | None = None

# Background thread that writes RPC requests to `_WRITER_HANDLE`
_WRITER_THREAD: threading.Thread | None = None

# Queue for requests.
_REQUEST_QUEUE = queue.Queue()

# Condition waited on by main execution threads until RPC responses are
# available.
_RESPONSE_AVAILABLE_CONDITION = threading.Condition()

# Buffer of inbound responses messages, keyed by unique request id.
_RESPONSE_BUFFER: dict[str, sandbox_rpc_pb2.RpcResponse] = {}

# Indicates whether _READER_THREAD has failed and future requests should
# Short-return.
_READER_CLOSED: bool = False


def handle_socket_io(request_data: bytes, server_address: str):
  """Processes a single request using a socket connection.

  Connects to the server, sends the request, reads the response, and then closes
  the connection. This runs in a worker thread.

  Args:
    request_data: The request data to send to the server.
    server_address: The address of the server to connect to.
  """
  host, port_str = server_address.split(":")
  port = int(port_str)

  try:
    # 1. Open a socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
      s.settimeout(5.0)  # Set a timeout for connect and subsequent operations

      # Connect to the server
      s.connect((host, port))

      # 2. Write the request
      s.sendall(request_data)

      # 3. Close the write side of the socket.
      # Note that we don't keep alive the connection.
      s.shutdown(socket.SHUT_WR)

      # 4. Read the response (this is the blocking part)
      response_chunks = []
      while True:
        # Read up to 4096 bytes at a time
        chunk = s.recv(4096)
        if not chunk:
          # Server closed the connection
          break
        response_chunks.append(chunk)

      response_message = sandbox_rpc_pb2.RpcResponse.FromString(
          b"".join(response_chunks)
      )
      with _RESPONSE_AVAILABLE_CONDITION:
        _RESPONSE_BUFFER[response_message.request_id] = response_message
        _RESPONSE_AVAILABLE_CONDITION.notify_all()
  except socket.error as e:
    print(f"[Worker ERROR] Socket error for request '{request_data}': {e}")
  except Exception as e:  # pylint: disable=broad-exception-caught
    print(f"[Worker ERROR] An unexpected error occurred: {e}")
  finally:
    print(f"[Worker] Finished processing request: '{request_data}'")


def _writer_loop_socket():
  """Writes requests to the socket server."""
  ip_address = os.environ.get("RPC_TOOL_STREAMING_IP_ADDRESS")
  if not ip_address:
    return
  worker_threads = []
  for request in iter(_REQUEST_QUEUE.get, None):
    # 1. Create a new thread for the socket I/O
    worker_thread = threading.Thread(
        target=handle_socket_io,
        args=(request.SerializeToString(), ip_address),
        name=f"Worker-{request}",
    )
    # 2. Start the thread immediately to handle the request
    worker_thread.start()
    worker_threads.append(worker_thread)
    print(
        f"[Reader] Scheduled request '{request}' on thread"
        f" {worker_thread.name}. Continuing to next queue item."
    )
  for worker_thread in worker_threads:
    worker_thread.join()
  print("[Reader] Loop finished (received 'None').")


def _writer_loop(writer: io.BufferedWriter) -> None:
  for request in iter(_REQUEST_QUEUE.get, None):
    serialized_request = request.SerializeToString()
    writer.write(len(serialized_request).to_bytes(4, sys.byteorder))
    writer.write(serialized_request)
    writer.flush()
  writer.close()


# This is an only-for-test hack so that asynchronous tests with mocked
# responses can ensure the writer flushes.
def _stop_writer() -> None:  # pylint: disable=unused-private-name
  # None is the sentinel value used in _writer_loop to halt.
  _REQUEST_QUEUE.put(None)
  if _WRITER_THREAD is not None:
    _WRITER_THREAD.join()


def _read_all(
    reader: io.BufferedReader,
) -> Generator[sandbox_rpc_pb2.RpcResponse, None, None]:
  """Reads from `reader` until EOF or some failure.

  Args:
    reader: the handle to read rpc responses from.

  Yields:
    Every sandbox_rpc_pb2.RpcResponse in the stream.
  """
  while True:
    # Consume the next message
    # (It is a 4 byte size header followed by binary proto.)
    try:
      response_bytes = reader.read(4)
      # A too-short size header or a size header of 0 indicate a closed pipe.
      if response_bytes is None or len(response_bytes) < 4:
        return
      response_size = int.from_bytes(response_bytes, sys.byteorder)
      if response_size is None or response_size < 0:
        return
    except Exception as e:  # pylint: disable=broad-exception-caught
      sys.stderr.write("RPC input reader encountered an error: %s\n" % e)
      return
    yield sandbox_rpc_pb2.RpcResponse.FromString(reader.read(response_size))


def _reader_loop(reader: io.BufferedReader) -> None:
  for response in _read_all(reader):
    with _RESPONSE_AVAILABLE_CONDITION:
      _RESPONSE_BUFFER[response.request_id] = response
      _RESPONSE_AVAILABLE_CONDITION.notify_all()
  # Control reaches here iff reading failed (or ended naturally)
  # Mark as finished.
  with _RESPONSE_AVAILABLE_CONDITION:
    global _READER_CLOSED
    _READER_CLOSED = True
    _RESPONSE_AVAILABLE_CONDITION.notify_all()


def set_fifos(reader_path: str = "", writer_path: str = "") -> None:
  reader = open(reader_path, "rb") if reader_path else None
  writer = open(writer_path, "wb") if writer_path else None
  set_reader_and_writer(reader, writer)


def set_reader_and_writer(
    reader_handle: io.BufferedReader | None,
    writer_handle: io.BufferedWriter | None,
) -> None:
  """Sets the reader and writer handles for rpcs.

  Should be called before running any user code that might
  import async_sandbox_rpc

  Args:
    reader_handle: the handle through which to receive incoming RpcResponses. If
      None will default to legacy behavior (/dev/fd/3)
    writer_handle: the handle through which to receive incoming RpcRequests. If.
      None will default to legacy behavior (/dev/fd/4)
  """
  with _INIT_LOCK:
    global _READER_HANDLE
    global _WRITER_HANDLE
    _READER_HANDLE, _WRITER_HANDLE = reader_handle, writer_handle


def _start_reader_and_writer_for_pipes() -> None:
  """Ensure that the reader and writer daemons have started."""
  with _INIT_LOCK:
    global _READER_THREAD
    global _WRITER_THREAD
    if _READER_THREAD is not None:
      return
    reader_handle, writer_handle = _READER_HANDLE, _WRITER_HANDLE
    if reader_handle is None:
      reader_handle = os.fdopen(3, "rb", closefd=False)
    _READER_THREAD = threading.Thread(
        target=_reader_loop, args=(reader_handle,), daemon=True
    )
    _READER_THREAD.start()
    if writer_handle is None:
      writer_handle = os.fdopen(4, "wb", closefd=False)
    _WRITER_THREAD = threading.Thread(
        target=_writer_loop, args=(writer_handle,), daemon=True
    )
    _WRITER_THREAD.start()


def _start_writer_thread_for_socket() -> None:
  """Ensure that the writer daemon has started for socket based RPCs."""
  with _INIT_LOCK:
    global _WRITER_THREAD
    _WRITER_THREAD = threading.Thread(
        target=_writer_loop_socket, args=(), daemon=True
    )
    _WRITER_THREAD.start()


def make_async_rpc_for_pipes(
    request: sandbox_rpc_pb2.RpcRequest,
) -> sandbox_rpc_pb2.RpcResponse:
  """Sends an RPC out of the sandbox via pipes. Thread-safe.

  Args:
    request: request to forward out of the sandbox

  Returns:
    string response from the external world
  """
  try:
    _start_reader_and_writer_for_pipes()
  except OSError as err:
    sys.stderr.write(
        "Unable to initialize sandbox rpc handler with error: %s\n" % err
    )
    return sandbox_rpc_pb2.RpcResponse()
  # Assign a unique id, and enqueue request.
  request_id = str(uuid.uuid4())
  request.id = request_id
  _REQUEST_QUEUE.put(request)
  with _RESPONSE_AVAILABLE_CONDITION:
    while True:
      # Check buffer FIRST, because pipe behavior can cause time travel.
      if request_id in _RESPONSE_BUFFER.keys():
        return _RESPONSE_BUFFER.pop(request_id)
      # If not in buffer, check if the reader closed (if it did, buffer will
      # never have keys it doesn't have now)
      if _READER_CLOSED:
        break
      # Then wait for more responses to be signaled.
      _RESPONSE_AVAILABLE_CONDITION.wait()
  return sandbox_rpc_pb2.RpcResponse()


def make_async_rpc_via_socket(
    request: sandbox_rpc_pb2.RpcRequest,
) -> sandbox_rpc_pb2.RpcResponse:
  """Sends an RPC out of the sandbox via socket. Thread-safe.

  Args:
    request: request to forward out of the sandbox

  Returns:
    string response from the external world
  """
  try:
    _start_writer_thread_for_socket()
  except OSError as err:
    sys.stderr.write(
        "Unable to initialize sandbox rpc handler with error: %s\n" % err
    )
    return sandbox_rpc_pb2.RpcResponse()
  # Assign a unique id, and enqueue request.
  request_id = str(uuid.uuid4())
  request.id = request_id
  _REQUEST_QUEUE.put(request)
  with _RESPONSE_AVAILABLE_CONDITION:
    while True:
      # Check buffer FIRST, because pipe behavior can cause time travel.
      if request_id in _RESPONSE_BUFFER.keys():
        return _RESPONSE_BUFFER.pop(request_id)
      # If not in buffer, check if the reader closed (if it did, buffer will
      # never have keys it doesn't have now)
      if _READER_CLOSED:
        break
      # Then wait for more responses to be signaled.
      _RESPONSE_AVAILABLE_CONDITION.wait()
  return sandbox_rpc_pb2.RpcResponse()


def make_async_rpc(
    request: sandbox_rpc_pb2.RpcRequest,
) -> sandbox_rpc_pb2.RpcResponse:
  """Sends an RPC out of the sandbox via pipes. Thread-safe.

  Args:
    request: request to forward out of the sandbox

  Returns:
    RpcResponse from the external world
  """
  if os.environ.get("RPC_TOOL_STREAMING_IP_ADDRESS"):
    return make_async_rpc_via_socket(request)
  else:
    return make_async_rpc_for_pipes(request)


def run_tool(
    name: str,
    operation_id: str,
    parameters: str,
    execution_index: int,
) -> sandbox_rpc_pb2.RunToolResponse:
  """Runs a tool with the given name and id, passing in parameters.

  Args:
    name: The name of the tool.
    operation_id: The name of the operation to perform.
    parameters: The parameters to pass to the tool.
    execution_index: The order of this tool call produced by the model.

  Returns:
    A string that contains the response from the tool.
  """
  return make_async_rpc(
      sandbox_rpc_pb2.RpcRequest(
          run_tool_request=sandbox_rpc_pb2.RunToolRequest(
              name=name,
              operation_id=operation_id,
              parameters=parameters,
              execution_index=execution_index,
          )
      )
  ).run_tool_response


def run_tool_parse_result(
    name: str,
    operation_id: str,
    parameters: dict[str, Any],
    return_type: type[Any],
    scope: dict[str, Any],
    strict: bool = False,
    ignore_unrecognized_fields: bool = False,
    model_invisible_fields: Union[list[str], None] = None,
    use_concise_error: bool = False,
    execution_index: int = 0,
) -> Any:
  """Runs a tool and parses result into a given return type.

  Args:
    name: The name of the tool.
    operation_id: The name of the operation to perform.
    parameters: The parameters to pass to the tool.
    return_type: The Python type to parse the tool response as.
    scope: The scope to resolve types in.
    strict: Whether errors in parsing the result should result in an error
    ignore_unrecognized_fields: Whether unrecognized fields in the tool response
      should be ignored.
    model_invisible_fields: Response fields that should be hidden from model.
    use_concise_error: see sandbox_rpc.parse_tool_response
    execution_index: The order of this tool call produced by the model.

  Returns:
    An instance of the return_type constructed using the result
    of the tool. If response is not decodable as JSON, raises a
    JSONDecodeError. If the JSON is not decodable as the passed in type,
    then returns a named tuple that corresponds to the JSON.
  """
  parameters = {k: v for k, v in parameters.items() if v is not None}
  response = run_tool(
      name=name,
      operation_id=operation_id,
      parameters=json.dumps(
          parameters, cls=sandbox_rpc.DataclassJSONEncoder, sort_keys=True
      ),
      execution_index=execution_index,
  )
  with tool_operation_error.wrap_exception(name, operation_id, parameters):
    return sandbox_rpc.parse_tool_response(
        tool_name=name,
        response=response,
        return_type=return_type,
        scope=scope,
        strict=strict,
        ignore_unrecognized_fields=ignore_unrecognized_fields,
        model_invisible_fields=model_invisible_fields,
        use_concise_error=use_concise_error,
    )
