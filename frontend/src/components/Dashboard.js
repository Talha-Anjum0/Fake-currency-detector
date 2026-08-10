"use client";

import React from "react";
import VerdictCard from "./VerdictCard";
import ZoneGrid from "./ZoneGrid";
import styles from "./Dashboard.module.css";

export default function Dashboard({ result, onReset, originalImageURL }) {
  if (!result) return null;

  return (
    <div className={`glass-panel animate-fade-in ${styles.dashboard}`}>
      <div className={styles.header}>
        <h2>Analysis Results</h2>
        <button className="btn btn-secondary" onClick={onReset}>
          Scan Another Note
        </button>
      </div>

      <div className={styles.topRow}>
        <div className={styles.verdictWrapper}>
          <VerdictCard 
            isFake={result.is_fake} 
            confidence={result.confidence} 
            riskLevel={result.risk_level} 
          />
        </div>
      </div>
      
      <div className={styles.statsRow}>
        <div className="glass-panel" style={{ padding: '1rem 1.5rem', flex: 1 }}>
          <div className={styles.statLabel}>ZONES ANALYZED</div>
          <div className={styles.statValue}>{result.zones_analyzed}</div>
        </div>
        <div className="glass-panel" style={{ padding: '1rem 1.5rem', flex: 1, borderLeft: '3px solid var(--success)' }}>
          <div className={styles.statLabel}>ZONES PASSED</div>
          <div className={styles.statValue}>{result.zones_passed}</div>
        </div>
        <div className="glass-panel" style={{ padding: '1rem 1.5rem', flex: 1, borderLeft: '3px solid var(--error)' }}>
          <div className={styles.statLabel}>ZONES FAILED</div>
          <div className={styles.statValue}>{result.zones_failed}</div>
        </div>
        <div className="glass-panel" style={{ padding: '1rem 1.5rem', flex: 1 }}>
          <div className={styles.statLabel}>PROCESSING TIME</div>
          <div className={styles.statValue}>{result.processing_ms}ms</div>
        </div>
      </div>

      <ZoneGrid zones={result.zone_details} />
      
      {result.heatmap_base64 && (
        <div className="glass-panel" style={{ padding: '1.5rem', marginTop: '2rem' }}>
          <h3 style={{ fontSize: '1.25rem', marginBottom: '1rem', borderBottom: '1px solid var(--border-color)', paddingBottom: '0.75rem' }}>
            AI Vision Heatmap (Grad-CAM)
          </h3>
          <div style={{ display: 'flex', gap: '2rem', flexWrap: 'wrap' }}>
            <div style={{ flex: '1', minWidth: '300px' }}>
              <p style={{ color: 'var(--text-secondary)', lineHeight: 1.6, marginBottom: '1rem' }}>
                This heatmap reveals exactly what the AI was looking at when making its decision. 
                Areas glowing <span style={{ color: 'var(--error)', fontWeight: 'bold' }}>red/yellow</span> indicate high mathematical importance to the final score, while blue areas were ignored.
              </p>
            </div>
            <div style={{ flex: '2', minWidth: '300px', display: 'flex', justifyContent: 'center', gap: '1rem', alignItems: 'center' }}>
              {originalImageURL && (
                <div style={{ textAlign: 'center', flex: 1 }}>
                  <img 
                    src={originalImageURL} 
                    alt="Original Photo" 
                    style={{ maxWidth: '100%', maxHeight: '300px', objectFit: 'contain', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)', boxShadow: '0 8px 32px rgba(0,0,0,0.3)' }}
                  />
                  <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Original Photo</div>
                </div>
              )}
              <div style={{ textAlign: 'center', flex: 1 }}>
                <img 
                  src={`data:image/jpeg;base64,${result.heatmap_base64}`} 
                  alt="AI Vision Heatmap" 
                  style={{ maxWidth: '100%', maxHeight: '300px', objectFit: 'contain', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)', boxShadow: '0 8px 32px rgba(0,0,0,0.3)' }}
                />
                <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>AI Heatmap</div>
              </div>
            </div>
          </div>
        </div>
      )}
      
      <div className={styles.footerInfo}>
        <p>Scan ID: {result.scan_id}</p>
        <p>Model Version: {result.model_version}</p>
      </div>
    </div>
  );
}
