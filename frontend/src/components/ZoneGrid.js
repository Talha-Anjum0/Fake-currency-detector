"use client";

import React from "react";
import styles from "./ZoneGrid.module.css";

const STATUS_ICONS = {
  PASS: "✓",
  FAIL: "✗",
  SUSPICIOUS: "!",
  SKIPPED: "-",
};

export default function ZoneGrid({ zones }) {
  if (!zones || Object.keys(zones).length === 0) return null;

  return (
    <div className={styles.container}>
      <h3 className={styles.title}>Security Zone Analysis (Module 4)</h3>
      <div className={styles.grid}>
        {Object.entries(zones).map(([zoneName, data]) => {
          const formattedName = zoneName.replace(/_/g, " ").toUpperCase();
          const themeClass = 
            data.status === "PASS" ? styles.pass :
            data.status === "FAIL" ? styles.fail :
            data.status === "SUSPICIOUS" ? styles.suspicious : styles.skipped;

          return (
            <div key={zoneName} className={`glass-panel ${styles.zoneCard}`}>
              <div className={styles.cardHeader}>
                <h4 className={styles.zoneName}>{formattedName}</h4>
                <div className={`${styles.badge} ${themeClass}`}>
                  <span className={styles.icon}>{STATUS_ICONS[data.status]}</span>
                  {data.status}
                </div>
              </div>
              <p className={styles.reason}>{data.reason}</p>
              
              <div className={styles.scoreBar}>
                <div 
                  className={`${styles.scoreFill} ${themeClass}`} 
                  style={{ width: `${Math.max(5, data.score * 100)}%` }}
                ></div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
