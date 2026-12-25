# Reachy Pet launcher

A Mac app that starts and stops the robot and the pet in `apps/reachy-bridge`.

macOS grants the camera and microphone to the app that starts a program. This app starts the pet, so it holds both permissions, and anything else, such as a Claude session, starts the pet through the app.

## Use it from a script

```bash
~/.reachy-pet/reachy-pet start taiwanese   # or qwen, or apple; returns once the pet listens
~/.reachy-pet/reachy-pet status
~/.reachy-pet/reachy-pet stop              # returns once the robot sleeps
```

`start` opens the app if needed. A problem prints `problem: <why>` and exits with 1. The command talks to the app through `~/.reachy-pet/control.sock`, which only the same Mac user can open.

## Files

| Path in `~/.reachy-pet` | What it is |
| --- | --- |
| `config` | `SERIAL=<the robot's USB port>` |
| `pet/src`, `pet/venv` | the code and Python packages for `qwen` and `apple` |
| `taiwanese/src`, `taiwanese/venv`, `taiwanese/pet.json` | the same for `taiwanese`, with its own settings |
| `logs/daemon.log`, `logs/pet.log` | the robot's and the pet's log of the latest run |

To update the pet's code, stop it and run `git pull` in its `src`. The robot software is installed in `venv`, so a change to `src/reachy_mini` also needs a reinstall there. Run `git lfs pull` in `src` before that reinstall: the clones hold only placeholders for the large model and firmware files, and installing those breaks the robot software.

## Build and test

```bash
swift test        # uses stand-ins for the robot and the pet, so nothing moves
./build-app.sh    # builds, signs and installs the app in ~/Applications
```

Sign every build with the same certificate. macOS ties the permissions to it, and asks again when it changes.
