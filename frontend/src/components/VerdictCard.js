"use client";

import React from "react";
import styles from "./VerdictCard.module.css";

export default function VerdictCard({ isFake, confidence, riskLevel }) {
  const isGenuine = !isFake;
  const verdictText = isGenuine ? "GENUINE" : "FAKE";
  const themeClass = isGenuine ? styles.success : styles.error;
  
  // Format confidence to percentage
  const confPercent = Math.round(confidence * 100);
  
  // SVG Circle calculations
  const radius = 40;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (confPercent / 100) * circumference;

  return (
    <div className={`glass-panel ${styles.card}`}>
      <div className={styles.verdictSection}>
        <h3 className={styles.label}>OVERALL VERDICT</h3>
        <div className={`${styles.verdict} ${themeClass}`}>
          {verdictText}
        </div>
        <div className={styles.risk}>
          Risk Level: <span className={themeClass}>{riskLevel}</span>
        </div>
      </div>
      
      <div className={styles.confidenceSection}>
        <div className={styles.ringContainer}>
          <svg className={styles.ring} width="120" height="120" viewBox="0 0 100 100">
            <circle 
              className={styles.ringBackground} 
              cx="50" cy="50" r={radius} 
              strokeWidth="8"
            />
            <circle 
              className={`${styles.ringProgress} ${themeClass}`} 
              cx="50" cy="50" r={radius} 
              strokeWidth="8"
              strokeDasharray={circumference}
              strokeDashoffset={strokeDashoffset}
              transform="rotate(-90 50 50)"
            />
          </svg>
          <div className={styles.ringText}>
            <span className={styles.percent}>{confPercent}%</span>
            <span className={styles.confLabel}>Confidence</span>
          </div>
        </div>
      </div>
    </div>
  );
}
