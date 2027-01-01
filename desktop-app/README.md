# LuminescenceLab Windows desktop app

This Electron wrapper opens the existing LuminescenceLab Streamlit application
in a native Windows window. The installer, shortcut, Start menu entry, title,
and application icon are named `LuminescenceLab`.

It supports two distribution modes:

- **Online:** the small installer opens the hosted Streamlit application.
- **Offline:** the larger installer bundles the scientific application, data,
  and a portable Python runtime. It starts Streamlit only on `127.0.0.1` and
  does not require internet access.

Both installers use the same `app.py`, supporting modules, database, assets,
and user interface.

## Build locally

```powershell
cd desktop-app
npm install
npm run dist
```

The Windows installer will be created in `desktop-app/dist`.

## Build the online installer

```powershell
npm run dist:online
```

This is the same small wrapper as `npm run dist`; it does not contain the
Python runtime or scientific application source.

## Build the offline installer

Prepare `desktop-app/runtime` as a relocatable Windows Python environment
containing the dependencies from `requirements.txt`, plus Streamlit. The
runtime must include `runtime/python.exe` and its corresponding standard
library and installed packages.

Verify and build it with:

```powershell
npm run dist:offline
```

The offline build verifies that Python and the required modules are present,
then creates `LuminescenceLab-Offline-Setup-<version>.exe`.

The offline runtime must be portable: paths in `pyvenv.cfg`, package metadata,
or launcher scripts must not refer to the maintainer's build machine. Test the
result on a clean Windows computer before distribution.
