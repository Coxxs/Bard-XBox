"""Pre-processing needed before pylatex code runs."""

import subprocess


def code_imports_pylatex(code: str) -> bool:
  if "import pylatex" in code or "from pylatex" in code:
    return True
  return False


def prepare_for_pylatex() -> None:
  """Create a symlink to /usr/bin/pylatex in the working directory.

  This is needed for pylatex to work. See b/362851223#comment14 for additional
  details.
  """
  subprocess.run(
      ["ln", "-s", "/usr/bin/pdflatex", "/home/bard/pdflatex"], check=False
  )
