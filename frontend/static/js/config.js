// API configuration - kept separate from UI logic so the backend URL/base
// path can be changed without touching app.js. Empty string = same-origin
// (the frontend is served by the FastAPI app itself, so relative paths work).
const APP_CONFIG = {
  API_BASE_URL: "",
  INFO_ENDPOINT: "/api/v1/info",
  ANALYSES_ENDPOINT: "/api/v1/analyses",
  PREDICT_ENDPOINT: "/api/v1/predict",
  REPORT_ENDPOINT: "/api/v1/report",
  HEALTH_ENDPOINT: "/health",
  CALIBRATION_ENDPOINT: "/api/v1/calibration",
};
