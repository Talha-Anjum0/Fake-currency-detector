"use client";

import React, { useCallback, useState } from "react";
import styles from "./UploadZone.module.css";
import WebcamZone from "./WebcamZone";

export default function UploadZone({ onImageSelected, isAnalyzing, uploadedImageURL }) {
  const [isDragging, setIsDragging] = useState(false);
  const [mode, setMode] = useState("upload"); // "upload" or "camera"

  // Prevent browser from opening dragged files if dropped outside the zone
  React.useEffect(() => {
    const preventDefault = (e) => e.preventDefault();
    window.addEventListener("dragover", preventDefault);
    window.addEventListener("drop", preventDefault);
    return () => {
      window.removeEventListener("dragover", preventDefault);
      window.removeEventListener("drop", preventDefault);
    };
  }, []);

  const handleDrag = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setIsDragging(true);
    } else if (e.type === "dragleave") {
      setIsDragging(false);
    }
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onImageSelected(e.dataTransfer.files[0]);
    }
  }, [onImageSelected]);

  const handleChange = (e) => {
    e.preventDefault();
    if (e.target.files && e.target.files[0]) {
      onImageSelected(e.target.files[0]);
      // Reset input value so the same file can be selected again
      e.target.value = null;
    }
  };

  return (
    <div className="glass-panel animate-fade-in" style={{ padding: "2rem", textAlign: "center" }}>
      <div className={styles.container}>
        <h2 style={{ marginBottom: "0.5rem" }}>Analyze Currency Note</h2>
        
        <div className={styles.toggleGroup}>
          <button 
            className={`${styles.toggleBtn} ${mode === 'upload' ? styles.active : ''}`}
            onClick={() => setMode('upload')}
            disabled={isAnalyzing}
          >
            <svg className={styles.toggleIcon} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
              <polyline points="17 8 12 3 7 8"></polyline>
              <line x1="12" y1="3" x2="12" y2="15"></line>
            </svg>
            Upload File
          </button>
          <button 
            className={`${styles.toggleBtn} ${mode === 'camera' ? styles.active : ''}`}
            onClick={() => setMode('camera')}
            disabled={isAnalyzing}
          >
            <svg className={styles.toggleIcon} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path>
              <circle cx="12" cy="13" r="4"></circle>
            </svg>
            Live Camera
          </button>
        </div>

        {mode === 'camera' ? (
          <WebcamZone onImageSelected={onImageSelected} isAnalyzing={isAnalyzing} />
        ) : (
          <div 
            className={`${styles.dropZone} ${isDragging ? styles.dragging : ""} ${isAnalyzing ? styles.analyzing : ""}`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={(e) => {
              if (!isAnalyzing && e.target.id !== 'file-upload') {
                document.getElementById('file-upload')?.click();
              }
            }}
            style={uploadedImageURL && isAnalyzing ? { 
              backgroundImage: `url(${uploadedImageURL})`, 
              backgroundSize: 'contain', 
              backgroundPosition: 'center', 
              backgroundRepeat: 'no-repeat',
              backgroundColor: '#000'
            } : {}}
          >
            <input 
              type="file" 
              id="file-upload" 
              className={styles.fileInput} 
              accept="image/jpeg, image/png, image/webp" 
              onChange={handleChange}
              disabled={isAnalyzing}
            />
            
            {isAnalyzing ? (
              <div className={styles.loaderContent} style={{ backgroundColor: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(4px)', padding: '2rem', borderRadius: 'var(--radius-sm)' }}>
                <div className={styles.spinner}></div>
                <p style={{ color: 'white', fontWeight: 500 }}>Running Security Analysis...</p>
              </div>
            ) : (
              <div className={styles.uploadLabel}>
                <svg className={styles.uploadIcon} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                  <polyline points="17 8 12 3 7 8"></polyline>
                  <line x1="12" y1="3" x2="12" y2="15"></line>
                </svg>
                <span className={styles.primaryText}>Click anywhere in this box to upload</span>
                <span className={styles.secondaryText}>or drag and drop JPG, PNG, WEBP</span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
