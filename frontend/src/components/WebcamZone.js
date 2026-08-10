"use client";

import React, { useRef, useState, useEffect, useCallback } from "react";
import styles from "./WebcamZone.module.css";

// --- Smart Detection Constants ---
// The note must fill at least this fraction of the guide box area to be "detected"
const FILL_THRESHOLD = 0.35;
// How many consecutive frames the note must be stable before auto-capturing
const STABLE_FRAMES_REQUIRED = 18; // ~0.6 seconds at ~30fps
// How different two frames must be (0-1) to be considered "moving"
const MOTION_THRESHOLD = 0.04;

export default function WebcamZone({ onImageSelected, isAnalyzing }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const analysisCanvasRef = useRef(null); // Hidden canvas used for pixel analysis
  const animFrameRef = useRef(null);
  const lastFrameDataRef = useRef(null);
  const stableFrameCountRef = useRef(0);

  const [hasPermission, setHasPermission] = useState(null);
  const [error, setError] = useState(null);
  const [autoMode, setAutoMode] = useState(true); // Auto-detect ON by default
  const [detectionState, setDetectionState] = useState("searching"); // "searching" | "detected" | "stable" | "captured"
  const [fillPercent, setFillPercent] = useState(0);
  const [countdown, setCountdown] = useState(0);

  const startCamera = async () => {
    setError(null);
    setHasPermission(null);
    stableFrameCountRef.current = 0;
    lastFrameDataRef.current = null;
    setDetectionState("searching");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "environment",
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setHasPermission(true);
    } catch (err) {
      console.error("Error accessing camera:", err);
      setHasPermission(false);
      setError("Camera access denied or no camera found.");
    }
  };

  useEffect(() => {
    startCamera();
    return () => {
      if (videoRef.current && videoRef.current.srcObject) {
        videoRef.current.srcObject.getTracks().forEach((track) => track.stop());
      }
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, []);

  // --- Core detection logic ---
  const analyzeFrame = useCallback(() => {
    const video = videoRef.current;
    const canvas = analysisCanvasRef.current;
    if (!video || !canvas || video.videoWidth === 0 || !autoMode || isAnalyzing) {
      animFrameRef.current = requestAnimationFrame(analyzeFrame);
      return;
    }

    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const W = 160; // Small analysis resolution for speed
    const H = 90;
    canvas.width = W;
    canvas.height = H;
    ctx.drawImage(video, 0, 0, W, H);

    const currentFrameData = ctx.getImageData(0, 0, W, H).data;

    // --- Motion Detection ---
    let motionScore = 0;
    if (lastFrameDataRef.current) {
      let diff = 0;
      for (let i = 0; i < currentFrameData.length; i += 4) {
        diff += Math.abs(currentFrameData[i] - lastFrameDataRef.current[i]);
        diff += Math.abs(currentFrameData[i + 1] - lastFrameDataRef.current[i + 1]);
        diff += Math.abs(currentFrameData[i + 2] - lastFrameDataRef.current[i + 2]);
      }
      motionScore = diff / (currentFrameData.length / 4) / 255;
    }
    lastFrameDataRef.current = new Uint8ClampedArray(currentFrameData);

    // --- Note Area Detection (brightness contrast analysis inside guide box) ---
    // Guide box is roughly the center 80% wide, 50% tall of the frame
    const gx = Math.floor(W * 0.1);
    const gy = Math.floor(H * 0.25);
    const gw = Math.floor(W * 0.8);
    const gh = Math.floor(H * 0.5);

    let brightPixels = 0;
    let totalGuidePixels = gw * gh;

    for (let y = gy; y < gy + gh; y++) {
      for (let x = gx; x < gx + gw; x++) {
        const idx = (y * W + x) * 4;
        const r = currentFrameData[idx];
        const g = currentFrameData[idx + 1];
        const b = currentFrameData[idx + 2];
        // Brightness: currency notes are lighter/more uniform than dark backgrounds
        const brightness = (r + g + b) / 3;
        if (brightness > 100) brightPixels++;
      }
    }

    const fill = brightPixels / totalGuidePixels;
    setFillPercent(Math.round(fill * 100));

    const noteDetected = fill > FILL_THRESHOLD;
    const isMoving = motionScore > MOTION_THRESHOLD;

    if (noteDetected && !isMoving) {
      stableFrameCountRef.current++;
      const progress = Math.min(stableFrameCountRef.current / STABLE_FRAMES_REQUIRED, 1);
      setCountdown(Math.round(progress * 100));
      setDetectionState(progress >= 1 ? "stable" : "detected");

      if (stableFrameCountRef.current >= STABLE_FRAMES_REQUIRED) {
        // AUTO CAPTURE!
        stableFrameCountRef.current = 0;
        setDetectionState("captured");
        captureImage();
        return; // Stop the loop — component will re-render
      }
    } else {
      // Reset if moving or note not detected
      if (stableFrameCountRef.current > 0) {
        stableFrameCountRef.current = Math.max(0, stableFrameCountRef.current - 3);
        setCountdown(Math.round((stableFrameCountRef.current / STABLE_FRAMES_REQUIRED) * 100));
      } else {
        setDetectionState(noteDetected ? "detected" : "searching");
        setCountdown(0);
      }
    }

    animFrameRef.current = requestAnimationFrame(analyzeFrame);
  }, [autoMode, isAnalyzing]);

  // Start/stop the detection loop based on autoMode
  useEffect(() => {
    if (hasPermission && autoMode && !isAnalyzing) {
      animFrameRef.current = requestAnimationFrame(analyzeFrame);
    }
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, [hasPermission, autoMode, isAnalyzing, analyzeFrame]);

  const captureImage = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (blob) {
          const file = new File([blob], "webcam-capture.jpg", { type: "image/jpeg" });
          onImageSelected(file);
        }
      },
      "image/jpeg",
      0.95
    );
  };

  const handleManualCapture = () => {
    stableFrameCountRef.current = 0;
    captureImage();
  };

  // --- Render: Error state ---
  if (hasPermission === false || error) {
    return (
      <div className={styles.webcamContainer}>
        <div className={styles.errorContainer}>
          <svg className={styles.errorIcon} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>
            <line x1="2" y1="2" x2="22" y2="22"></line>
          </svg>
          <h3>Camera Access Blocked</h3>
          <p style={{ marginTop: "0.5rem", fontSize: "0.9rem", color: "var(--text-secondary)" }}>
            Your browser blocked camera access, or you don't have a camera connected.
          </p>
          <div style={{ background: "rgba(0,0,0,0.3)", padding: "1rem", borderRadius: "8px", marginTop: "1rem", textAlign: "left", fontSize: "0.85rem" }}>
            <strong>How to fix this:</strong>
            <ul style={{ paddingLeft: "1.5rem", marginTop: "0.5rem" }}>
              <li>Click the small <strong>Camera Icon</strong> or <strong>Lock Icon</strong> in your browser's URL address bar.</li>
              <li>Change the Camera permission to <strong>"Allow"</strong>.</li>
              <li>If you are on a phone, ensure you are accessing via HTTPS or localhost.</li>
            </ul>
          </div>
          <button className={styles.retryBtn} onClick={startCamera}>
            I fixed it, Try Again
          </button>
        </div>
      </div>
    );
  }

  // Derive guide color from detection state
  const guideColor = {
    searching: "rgba(255,255,255,0.4)",
    detected:  "rgba(245,158,11,0.8)",  // amber — note found, stabilizing
    stable:    "rgba(16,185,129,0.9)",  // green — about to capture
    captured:  "rgba(16,185,129,1)",
  }[detectionState] || "rgba(255,255,255,0.4)";

  return (
    <div className={styles.webcamContainer}>
      {/* Hidden canvases */}
      <canvas ref={canvasRef} style={{ display: "none" }} />
      <canvas ref={analysisCanvasRef} style={{ display: "none" }} />

      {/* Video feed */}
      <video ref={videoRef} autoPlay playsInline muted className={styles.videoElement} />

      {/* Overlay with animated guide box */}
      <div className={styles.overlay}>
        {/* Status badge top */}
        <div className={styles.statusBadge} data-state={detectionState}>
          {detectionState === "searching" && "👁️ Place note inside the frame"}
          {detectionState === "detected"  && "📋 Hold still... stabilizing"}
          {detectionState === "stable"    && "✅ Capturing now!"}
          {detectionState === "captured"  && "📸 Photo taken!"}
        </div>

        {/* Guide rectangle */}
        <div
          className={styles.guide}
          style={{ borderColor: guideColor, boxShadow: `0 0 0 9999px rgba(0,0,0,0.45), 0 0 20px ${guideColor}` }}
        >
          {/* Corner markers */}
          <span className={styles.corner} style={{ top: -2, left: -2, borderColor: guideColor }} />
          <span className={styles.corner} style={{ top: -2, right: -2, borderColor: guideColor }} />
          <span className={styles.corner} style={{ bottom: -2, left: -2, borderColor: guideColor }} />
          <span className={styles.corner} style={{ bottom: -2, right: -2, borderColor: guideColor }} />

          {/* Progress arc overlay */}
          {autoMode && countdown > 0 && (
            <div className={styles.progressRing}>
              <svg viewBox="0 0 36 36" className={styles.progressSvg}>
                <circle
                  className={styles.progressBg}
                  cx="18" cy="18" r="15.9"
                  strokeWidth="3"
                />
                <circle
                  className={styles.progressFill}
                  cx="18" cy="18" r="15.9"
                  strokeWidth="3"
                  strokeDasharray={`${countdown} 100`}
                  stroke={detectionState === "stable" ? "var(--success)" : "var(--warning)"}
                  strokeLinecap="round"
                  transform="rotate(-90 18 18)"
                />
              </svg>
              <span className={styles.progressLabel}>{countdown}%</span>
            </div>
          )}
        </div>
      </div>

      {/* Analysis loading overlay */}
      {isAnalyzing && (
        <div className={styles.loaderContent}>
          <div className={styles.spinner}></div>
          <p>Running Security Analysis...</p>
        </div>
      )}

      {/* Bottom controls */}
      <div className={styles.controls}>
        {/* Auto mode toggle */}
        <button
          className={`${styles.modeToggle} ${autoMode ? styles.modeActive : ""}`}
          onClick={() => {
            setAutoMode((v) => !v);
            stableFrameCountRef.current = 0;
            setCountdown(0);
            setDetectionState("searching");
          }}
          title={autoMode ? "Switch to manual capture" : "Switch to auto-detect"}
        >
          {autoMode ? "⚡ Auto" : "🖐 Manual"}
        </button>

        {/* Manual capture button */}
        <button
          className={styles.captureBtn}
          onClick={handleManualCapture}
          disabled={isAnalyzing || !hasPermission}
          title="Capture Image"
        >
          <svg className={styles.captureIcon} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="12" cy="12" r="10"></circle>
            <circle cx="12" cy="12" r="3"></circle>
          </svg>
        </button>

        {/* Spacer to balance layout */}
        <div style={{ width: "70px" }} />
      </div>
    </div>
  );
}
