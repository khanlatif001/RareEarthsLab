const { app, BrowserWindow, shell } = require("electron");
const path = require("path");

const APP_URL =
  "https://rareearthslab-jxhqdrpyr3mtukkjbdaugf.streamlit.app/";

app.setName("LuminescenceLab");

function createWindow() {
  const window = new BrowserWindow({
    title: "LuminescenceLab",
    width: 1280,
    height: 800,
    minWidth: 900,
    minHeight: 600,
    icon: path.join(__dirname, "icon.ico"),
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  window.setMenuBarVisibility(false);
  window.loadURL(APP_URL);

  window.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });

  window.webContents.on("will-navigate", (event, url) => {
    const hostname = new URL(url).hostname;
    const isStreamlitNavigation =
      hostname === "share.streamlit.io" ||
      hostname.endsWith(".streamlit.app");

    if (!isStreamlitNavigation) {
      event.prevent();
      shell.openExternal(url);
    }
  });
}

app.whenReady().then(() => {
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
