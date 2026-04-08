"""Converts a JSON dictionary to namedtuples and other dirty cleanup."""

import ast
import collections
from collections.abc import Callable
import dataclasses
import inspect
import re
import textwrap
from typing import Any


def _to_camel_case(name: str) -> str:
  if "_" in name:
    return "".join(component.title() for component in name.split("_"))

  return name[0].upper() + name[1:]


def _to_snake_case(name: str) -> str:
  name = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
  return re.sub("([a-z0-9])([A-Z])", r"\1_\2", name).lower()


# NB: workaround for non-identifier parsing error in collections.namedtuple
def _sub_non_identifier_with_underscore(word: str) -> str:
  return word.replace(" ", "_").replace("/", "_")


def _singularize(word: str) -> str:
  return word[:-1] if word.endswith("s") else word


def json_to_namedtuple(json_dict: Any, name: str | None = None):
  """Recursively converts a JSON dictionaries to namedtuples."""
  if name:
    name = _sub_non_identifier_with_underscore(name)
  if isinstance(json_dict, list):
    singular_name = _to_camel_case(_singularize(name)) if name else None
    return [json_to_namedtuple(x, singular_name) for x in json_dict]

  if isinstance(json_dict, dict):
    camel_case_name = _to_camel_case(name) if name else None
    dict_data = {
        _to_snake_case(
            _sub_non_identifier_with_underscore(k)
        ): json_to_namedtuple(v, k)
        for k, v in json_dict.items()
    }
    namedtuple_type = collections.namedtuple(camel_case_name, dict_data.keys())
    return namedtuple_type(**dict_data)

  return json_dict


def create_method_doc(method, include_docstring: bool = False) -> str:
  """Create a method signature as a string."""
  signature = remove_dotpaths(str(inspect.signature(method)))
  name = method.__name__
  docstring = inspect.getdoc(method)
  if docstring and include_docstring:
    if "\n" in docstring:
      summary, body = docstring.split("\n", 1)
      docstring = f"{summary}\n{textwrap.indent(body, '  ')}\n  "
    return inspect.cleandoc("""
def {name}{signature}:
  \"\"\"{docstring}\"\"\"
  ...""".format(name=name, signature=signature, docstring=docstring))
  else:
    return inspect.cleandoc("""
def {name}{signature}:
  ...""".format(name=name, signature=signature))


def interface_doc(
    dataclasses: list[type[object]] | None = None,  # pylint: disable=redefined-outer-name
    methods: list[Callable[..., Any]] | None = None,
    include_docstrings: bool = False,
) -> str:
  """Print a short interface description."""

  dataclass_docs = [inspect.getsource(dc) for dc in dataclasses]

  method_docs = [
      create_method_doc(method, include_docstrings) for method in methods
  ]

  doc = ("").join(dataclass_docs) + "\n" + "\n".join(method_docs)

  # Make sure the python is valid:
  ast.parse(doc)

  return doc


def remove_dotpaths(input_string: str) -> str:
  # Use a substitution function to replace any matched dotpaths with just the
  # final name.
  def _substitution(match: re.Match[str]) -> str:
    return match.group(2)

  # This regex matches any type annotations which are dotpaths
  # We define a dotpath as any series of word characters separated by periods.
  return re.sub(r"(\w+\.)*(\w+)", _substitution, input_string)


def dataclass(cls):
  """Decorator that adds dc.dataclass and omits 'None' values from __repr__.

  Class decorator intended to decrease the verbosity of codegen objects by
  removing attributes that have a 'None' value.

  Args:
    cls: The class to decorate.

  Returns:
    `cls` wrapped in dataclasses.dataclass + a new __repr__.
  """

  def repr_wrapper(self):
    args = ", ".join(
        f"{field.name}={getattr(self, field.name)!r}"
        for field in dataclasses.fields(self)
        if getattr(self, field.name) is not None
    )
    return f"{type(self).__name__}({args})"

  cls = dataclasses.dataclass(cls)
  cls.__repr__ = repr_wrapper
  return cls
