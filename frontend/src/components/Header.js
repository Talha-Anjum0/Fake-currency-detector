"use client";

import React from "react";
import styles from "./Header.module.css";

export default function Header() {
  return (
    <header className={styles.header}>
      <div className="container flex-center">
        <h1 
          className={styles.title}
          onClick={() => window.location.href = '/'}
          style={{ cursor: 'pointer' }}
          title="Return to Home"
        >
          <span className={styles.accent}>Deep</span>Currency
        </h1>
        <p className={styles.subtitle}>AI-Powered Fraud Detection</p>
      </div>
    </header>
  );
}
