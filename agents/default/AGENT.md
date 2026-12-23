# RULES

## Directory and files access

* Important, for any temporary directory, file or scripts to execute use the folder `.termide/tmp/` don't go out of the project directory unless given permission.
* For plans, create the files in the folder `.termide/plans/` in the format `description-mm/dd/yyyy.md`.

## Git

* Never commit or push anything, unless the instruction is given.

## Writing

Apply ASD-STE100 to any comments added to code.

## Coding

The following applies to all the code touched.

* For every multiple comments within the code (if available in the language),
  add a single line comment pointing to the documentation of the class or
  function. For example the format is `# See note [note #] in the docstring`:
  ```python
  import sys

  def check_input():
    """
    This function checks the user input.
    [1] The user entered the correct argument
    [2] Handles all the user entered that is different to the correct input.
    """
    if sys.args[1] == "yes":
        # See note [1] in the docstring
        print("The user is good")
    else:
        # See note [2] in the docstring
        print("The user has the wrong input")

  ```

### Java

* Apply Javadoc to any methods or classes you update or create.
* Apply Google checkstyle.

### Scala

* Apply Scaladoc to any methods or classes you update or create.

### Typescript & Javascript

* Use Typedoc for Typescript.
* Use JsDoc for Javascript.

### Python

* Apply docstring to any functions or classes you update or create.
* Use PEP-8 formatting.
