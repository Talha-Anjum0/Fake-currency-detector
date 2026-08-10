"use client";

import { useState, useEffect } from "react";
import Header from "@/components/Header";
import UploadZone from "@/components/UploadZone";
import Dashboard from "@/components/Dashboard";
import { analyzeImage } from "@/utils/api";

export default function Home() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [uploadedImageURL, setUploadedImageURL] = useState(null);

  // Listen for browser back button
  useEffect(() => {
    const handlePopState = () => {
      if (window.location.hash !== "#result" && result) {
        setResult(null);
        setError(null);
        setUploadedImageURL(null);
      }
    };
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, [result]);

  const handleImageSelected = async (file) => {
    setError(null);
    setIsAnalyzing(true);
    
    const objectUrl = URL.createObjectURL(file);
    setUploadedImageURL(objectUrl);
    
    try {
      const data = await analyzeImage(file);
      setResult(data);
      // Push state to browser history so the back button works
      window.history.pushState({ page: "result" }, "Analysis Result", "#result");
    } catch (err) {
      setError(err.message || "Failed to analyze image. Ensure the backend is running.");
      setUploadedImageURL(null); // Clear on error so they can try again
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleReset = () => {
    setResult(null);
    setError(null);
    setUploadedImageURL(null);
    // Remove the hash from the URL without triggering a reload
    if (window.location.hash === "#result") {
      window.history.replaceState(null, "", window.location.pathname);
    }
  };

  return (
    <>
      <Header />
      
      <main className="container" style={{ marginTop: '2rem' }}>
        {error && (
          <div className="glass-panel animate-fade-in" style={{ 
            borderColor: 'var(--error)', 
            backgroundColor: 'var(--error-bg)',
            padding: '1rem 1.5rem',
            marginBottom: '2rem',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center'
          }}>
            <p style={{ color: 'var(--error)', fontWeight: 500 }}>{error}</p>
            <button 
              onClick={() => setError(null)}
              style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer' }}
            >
              ✕
            </button>
          </div>
        )}

        {!result ? (
          <UploadZone onImageSelected={handleImageSelected} isAnalyzing={isAnalyzing} uploadedImageURL={uploadedImageURL} />
        ) : (
          <Dashboard result={result} onReset={handleReset} originalImageURL={uploadedImageURL} />
        )}
      </main>
    </>
  );
}
