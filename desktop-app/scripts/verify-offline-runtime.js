const fs = require("fs");
const path = require("path");
const { spawnSync } = require("child_process");

const runtimeRoot = path.resolve(__dirname, "..", "runtime");
const pythonExecutable = path.join(runtimeRoot, "python.exe");

if (!fs.existsSync(pythonExecutable)) {
  console.error(
    "Offline runtime is missing. Add a portable Python runtime to desktop-app/runtime.",
  );
  process.exit(1);
}

const requiredModules = [
  "streamlit",
  "numpy",
  "pandas",
  "scipy",
  "matplotlib",
  "plotly",
  "colour",
  "pyparsing",
];
const check = spawnSync(
  pythonExecutable,
  [
    "-c",
    `import ${requiredModules.join(", ")}`,
  ],
  { encoding: "utf8" },
);

if (check.status !== 0) {
  console.error("The offline runtime is incomplete:");
  console.error(check.stderr || check.stdout);
  process.exit(check.status || 1);
}

console.log("Offline Python runtime verification succeeded.");
