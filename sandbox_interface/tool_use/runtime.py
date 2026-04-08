"""OpenAPI runtime dependencies.

Separate runtime dependencies for schema to shorten startup times for XBox, etc.
"""

from collections.abc import Iterator
import dataclasses
import enum
import json
import types
import typing
from typing import Any, ForwardRef, TypeVar, Union

T = TypeVar('T')

_ADDITIONAL_PROPERTIES_FIELD_NAME = 'additional_properties'


def _camel_case(string: str) -> str:
  if '_' in string:
    string = ''.join(x.title() for x in string.split('_'))
  return string[0].lower() + string[1:]


class FailedParseError(ValueError):
  """Failed parse."""


def proto_type_name(x: str) -> str:
  """Converts a Python type name into a proto type name."""

  return x[0].lower() + x[1:]


def is_optional(field: type[Any]) -> bool:
  return typing.get_origin(field) in (types.UnionType, Union) and type(
      None
  ) in typing.get_args(field)


def decode_json(json_str: str, expected_type: type[Any]) -> dict[str, Any]:
  if not json_str and (
      expected_type == str or str in typing.get_args(expected_type)
  ):
    # BTM tools sometimes returns invalid JSON when they want to return an
    # empty string. This should be fixed in BTM, but let's take care of
    # it here for now.
    json_str = '""'  # Valid JSON empty string.

  return json.loads(json_str)


def leaf_types(type_: type) -> Iterator[type]:  # pylint: disable=g-bare-generic
  """Iterates over the leaf types of a generic type."""

  if subtypes := typing.get_args(type_):
    for subtype in subtypes:
      yield from leaf_types(subtype)
  else:
    yield type_


def resolve_type_name(type_name: str, scope: dict[str, Any]) -> type[Any]:
  """Resolves type name in scope."""
  type_segments = type_name.split('.')
  qualified_type = scope[type_segments[0]]
  for type_segment in type_segments[1:]:
    qualified_type = getattr(qualified_type, type_segment)
  return qualified_type


def parse_response(
    response: Any,
    expected_type: type[T],
    scope: dict[str, Any],
    ignore_unrecognized_fields: bool = False,
    top_level: bool = False,
    model_invisible_fields: Union[list[str], None] = None,
) -> T:
  """Parses response."""

  if isinstance(expected_type, str):
    # Forward reference we need to resolve.
    expected_type = resolve_type_name(expected_type, scope)
  elif isinstance(expected_type, ForwardRef):  # pytype: disable=module-attr
    expected_type = resolve_type_name(expected_type.__forward_arg__, scope)

  if expected_type == types.NoneType and not response:
    return None

  if expected_type == typing.Any:
    return response

  if (
      # We are unwrapping the topmost message, and
      top_level
      # we have an object response that
      and isinstance(response, dict)
      # has one key only
      and len(response) == 1
      # then we have an object wrapping the primary response
      # due to making a roundtrip through protos.
      # This is because we convert JSON into protos and back into JSON
      # in Bard Tool Manager to enforce schema conformance, and that wraps
      # any actual response in another response object.
      # TODO(maciejkula): This might be more properly solved upstream in BTM.
  ):
    response_key = list(response.keys())[0]
    response_value = list(response.values())[0]

    # If we do have a proto wrapper, we expect the following:
    # 1. For objects, the name of the field will be a camelCase version
    #    of the Python type name.
    # 2. For unions, it will be a camelCase version of one of the options.
    # 3. For lists, it will be a camelCase version of the name of the
    #    list element type.
    for leaf_type in leaf_types(expected_type):
      if proto_type_name(leaf_type.__name__) != response_key:
        continue
      return parse_response(
          response_value,
          expected_type,
          scope,
          ignore_unrecognized_fields=ignore_unrecognized_fields,
          model_invisible_fields=model_invisible_fields,
      )
    # The names of the types don't match - probably (?) not a top-level
    # proto-induced wrapper.

  # We have a dataclass.
  if dataclasses.is_dataclass(expected_type) and isinstance(response, dict):
    fieldtypes = {
        field.name: field.type for field in dataclasses.fields(expected_type)
    }

    has_additional_properties = False
    for field_name, field_type in fieldtypes.items():
      if field_name == _ADDITIONAL_PROPERTIES_FIELD_NAME:
        has_additional_properties = True
        continue

      if is_optional(field_type):
        continue

      if field_name not in response:
        # A required field for the dataclass is not in the data.
        raise FailedParseError(
            f'Required field {field_name} not in {response}.'
        )

    remapped_response_keys = {}
    additional_properties = []
    if not ignore_unrecognized_fields:
      if model_invisible_fields is None:
        model_invisible_fields = []
      for key in response:
        if key not in fieldtypes and key not in model_invisible_fields:
          # Fallback - try camel case.
          camel_key = _camel_case(key)
          if camel_key in fieldtypes or key in model_invisible_fields:
            remapped_response_keys[key] = camel_key
            continue
          # additionalProperties is a dict of string type to specified type.
          # Update key type to the value type in additionalProperties dict.
          if has_additional_properties:
            additional_properties_type = fieldtypes[
                _ADDITIONAL_PROPERTIES_FIELD_NAME
            ]
            if is_optional(additional_properties_type):
              additional_properties_type = typing.get_args(
                  additional_properties_type
              )[0]
            fieldtypes[key] = typing.get_args(additional_properties_type)[1]
            additional_properties.append(key)
            continue
          # There is a key in the data that is not a field on the dataclass.
          raise FailedParseError(
              f'Key {key} (and {camel_key}) not present in {list(fieldtypes)}.'
          )

    ret_type = expected_type(
        # pylint: disable-next=g-complex-comprehension
        **{
            remapped_response_keys.get(key, key): parse_response(
                value,
                fieldtypes[remapped_response_keys.get(key, key)],
                scope,
                ignore_unrecognized_fields=ignore_unrecognized_fields,
                model_invisible_fields=model_invisible_fields,
            )
            for key, value in response.items()
            if key in fieldtypes and key not in additional_properties
        }
    )
    if additional_properties:
      ret_type.additional_properties = {
          remapped_response_keys.get(key, key): parse_response(
              value,
              fieldtypes[remapped_response_keys.get(key, key)],
              scope,
              ignore_unrecognized_fields=ignore_unrecognized_fields,
              model_invisible_fields=model_invisible_fields,
          )
          for key, value in response.items()
          if key in fieldtypes and key in additional_properties
      }
    return ret_type

  type_args = typing.get_args(expected_type)
  type_origin = typing.get_origin(expected_type)

  # We have the type we want.
  if not type_args and isinstance(response, expected_type):
    return response

  # Union.
  if type_origin == types.UnionType or type_origin == Union:
    primitive_types = [type(None), int, float, bool, str]
    if type(response) in primitive_types and type(response) in type_args:
      return response

    parse_errors = []

    # For unions, we first try a strict parse to get a best fitting subtype.
    for expected_subtype in type_args:
      try:
        return parse_response(
            response,
            expected_subtype,
            scope,
            ignore_unrecognized_fields=False,
            model_invisible_fields=model_invisible_fields,
        )
      except FailedParseError as e:
        parse_errors.append(e)
        continue

    # No strict parse: try a relaxed parse that allows extra keys.
    if ignore_unrecognized_fields:
      for expected_subtype in type_args:
        try:
          return parse_response(
              response,
              expected_subtype,
              scope,
              ignore_unrecognized_fields=True,
              model_invisible_fields=model_invisible_fields,
          )
        except FailedParseError as e:
          parse_errors.append(e)
          continue

    raise FailedParseError('\n'.join(str(e) for e in parse_errors))

  # List.
  if type_origin == list and isinstance(response, list):
    list_type = typing.get_args(expected_type)[0]
    return [
        # pylint: disable-next=g-complex-comprehension
        parse_response(
            x,
            list_type,
            scope,
            ignore_unrecognized_fields=ignore_unrecognized_fields,
            model_invisible_fields=model_invisible_fields,
        )
        for x in response
    ]

  # Dict.
  if type_origin == dict and isinstance(response, dict):
    dict_keys_type = typing.get_args(expected_type)[0]
    dict_values_type = typing.get_args(expected_type)[1]
    return dict(
        # pylint: disable-next=g-complex-comprehension
        **{
            key: parse_response(
                value,
                dict_values_type,
                scope,
                ignore_unrecognized_fields=ignore_unrecognized_fields,
                model_invisible_fields=model_invisible_fields,
            )
            for key, value in response.items()
            if isinstance(key, dict_keys_type)
        }
    )

  # Special built-in type case: int as float
  if isinstance(response, int) and expected_type == float:
    return float(response)

  # Enums
  if issubclass(expected_type, enum.Enum):
    return expected_type(response)

  if dataclasses.is_dataclass(expected_type) and not isinstance(response, dict):
    raise FailedParseError(
        f'Failed to parse {response} into {expected_type}. Expected a dict, got'
        f' {type(response)}.'
    )

  raise FailedParseError(f'Failed to parse {response} into {expected_type}.')
