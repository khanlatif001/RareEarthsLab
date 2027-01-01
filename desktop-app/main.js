const { app, BrowserWindow, shell } = require("electron");
const fs = require("fs");
const net = require("net");
const path = require("path");
const { spawn } = require("child_process");

const REMOTE_APP_URL =
  "https://rareearthslab-jxhqdrpyr3mtukkjbdaugf.streamlit.app/";
const OFFLINE_MODE =
  process.env.LUMINESCENCE_MODE === "offline" ||
  (app.isPackaged &&
    fs.existsSync(
      path.join(process.resourcesPath, "luminescence-runtime", "python.exe"),
    ));

let streamlitProcess = null;
let streamlitPort = null;

app.setName("LuminescenceLab");

function getOfflinePaths() {
  const resourcesRoot = process.resourcesPath;
  const developmentRoot = path.resolve(__dirname, "..");

  if (app.isPackaged) {
    return {
      applicationRoot: path.join(resourcesRoot, "luminescence-app"),
      pythonExecutable: path.join(resourcesRoot, "luminescence-runtime", "python.exe"),
    };
  }

  return {
    applicationRoot: developmentRoot,
    pythonExecutable: path.join(
      __dirname,
      "runtime",
      "python.exe",
    ),
  };
}

function findAvailablePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      server.close((error) => {
        if (error) {
          reject(error);
        } else {
          resolve(address.port);
        }
      });
    });
  });
}

function waitForServer(url, timeoutMilliseconds = 30000) {
  const startedAt = Date.now();

  return new Promise((resolve, reject) => {
    const check = () => {
      const request = net.createConnection(
        { host: "127.0.0.1", port: streamlitPort },
        () => {
          request.destroy();
          resolve();
        },
      );

      request.once("error", () => {
        if (Date.now() - startedAt >= timeoutMilliseconds) {
          reject(new Error(`Timed out waiting for ${url}`));
        } else {
          setTimeout(check, 250);
        }
      });
    };

    check();
  });
}

async function startOfflineApplication() {
  const { applicationRoot, pythonExecutable } = getOfflinePaths();
  streamlitPort = await findAvailablePort();

  streamlitProcess = spawn(
    pythonExecutable,
    [
      "-m",
      "streamlit",
      "run",
      path.join(applicationRoot, "app.py"),
      "--server.headless",
      "true",
      "--server.address",
      "127.0.0.1",
      "--server.port",
      String(streamlitPort),
      "--browser.gatherUsageStats",
      "false",
    ],
    {
      cwd: applicationRoot,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS: "false",
      },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );

  streamlitProcess.stdout.on("data", (data) => {
    console.log(`[Streamlit] ${data}`);
  });
  streamlitProcess.stderr.on("data", (data) => {
    console.error(`[Streamlit] ${data}`);
  });
  streamlitProcess.once("exit", (code, signal) => {
    if (code !== 0 && signal !== "SIGTERM") {
      console.error(`Streamlit exited with code ${code}, signal ${signal}`);
    }
  });

  const url = `http://127.0.0.1:${streamlitPort}/`;
  await waitForServer(url);
  return url;
}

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
  window.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: "deny" };
  });

  window.webContents.on("will-navigate", (event, url) => {
    const hostname = new URL(url).hostname;
    const isLocalApplication =
      OFFLINE_MODE && hostname === "127.0.0.1";
    const isStreamlitNavigation =
      hostname === "share.streamlit.io" ||
      hostname.endsWith(".streamlit.app");

    if (!isLocalApplication && !isStreamlitNavigation) {
      event.prevent();
      shell.openExternal(url);
    }
  });

  if (OFFLINE_MODE) {
    startOfflineApplication()
      .then((url) => window.loadURL(url))
      .catch((error) => {
        console.error(error);
        window.loadURL(
          `data:text/html;charset=utf-8,${encodeURIComponent(
            "<h1>Unable to start LuminescenceLab</h1>" +
              "<p>The bundled offline application could not start. " +
              "Please reinstall LuminescenceLab or use the online installer.</p>",
          )}`,
        );
      });
  } else {
    window.loadURL(REMOTE_APP_URL);
  }
}

app.whenReady().then(() => {
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("before-quit", () => {
  if (streamlitProcess && !streamlitProcess.killed) {
    streamlitProcess.kill("SIGTERM");
  }
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
