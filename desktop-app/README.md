# LuminescenceLab Windows desktop app

This Electron wrapper opens the existing LuminescenceLab Streamlit application
in a native Windows window. The installer, shortcut, Start menu entry, title,
and application icon are named `LuminescenceLab`.

## Build locally

```powershell
cd desktop-app
npm install
npm run dist
```

The Windows installer will be created in `desktop-app/dist`.
