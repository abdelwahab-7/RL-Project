import React from 'react';
import './IntroPage.css';

const IntroPage = ({ onStart }) => {
  return (
    <div className="arcade-container">
        {/* The CRT Screen Effect Overlay */}
        <div className="scanlines"></div>

        <div className="arcade-content">
            <h1 className="neon-title text-blink-slow">
                WELCOME TO THE<br />
                <span className="rl-highlight">RL WORLD</span><br />
                :))
            </h1>

            <div className="coin-slot">
                <p className="insert-coin text-blink-fast">INSERT COIN</p>
                {/* This button will eventually take us to the Home Page */}
                <button className="press-start-btn" onClick={onStart}>
                    PRESS START
                </button>
            </div>

            <div className="credits">
                Currently loaded: DQN Protocol v1.0
            </div>
        </div>
    </div>
  );
};

export default IntroPage;
