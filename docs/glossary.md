# Glossary

Every new term we meet while building the project, in plain words. Add to it as you learn.

| Term | Meaning |
| --- | --- |
| Repository (repo) | A project folder tracked by Git, with its full history of changes. |
| Commit | A saved snapshot of the project with a message saying what changed. |
| Virtual environment (venv) | A private Python installation for one project, so its libraries don't clash with other projects. |
| requirements.txt | The list of Python libraries the project needs; `pip install -r requirements.txt` installs them all. |
| CI (Continuous Integration) | A robot (GitHub Actions) that runs the tests on every push, so broken code is caught immediately. |
| Test (pytest) | A small piece of code that checks another piece of code gives the expected result. |
| Linter (ruff) | A tool that reads code and flags style problems and likely bugs without running it. |
Add-Content docs/glossary.md @"
| Smart App Control | A Windows security feature that blocks unsigned .exe files, such as pip.exe or pytest.exe from a venv. |
| python -m | Runs a tool through python.exe (python -m pip, python -m pytest), which avoids the Smart App Control block and always uses the active venv. |
| Wheel (.whl) | A pre-built package that pip installs directly; its name says which Python and OS it is for (cp314-win_amd64). |
| Branch | A parallel copy of the project where you work safely before merging into main. |
| Pull Request (PR) | A request to merge a branch into main, where CI runs and someone reviews the changes. |
| Interpreter | The Python program that runs your code; the editor must point to the one inside .venv. |
"@
