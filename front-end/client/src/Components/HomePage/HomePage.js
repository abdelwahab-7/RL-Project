import React, { useEffect, useRef } from 'react';
import './HomePage.css';

// Images
// import cartpoleImg from './CartPole.png'; 
import frozenImg from './FrozenLake.png';
import breakoutImg from './BreakOut.png';
import mountainImg from './MountainCar.png'; 

const HomePage = ({ onNavigate }) => {
  const sectionsRef = useRef([]);

  useEffect(() => {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('active');
        }
      });
    }, { threshold: 0.3 });

    sectionsRef.current.forEach((section) => {
      if (section) observer.observe(section);
    });

    return () => observer.disconnect();
  }, []);

  const addToRefs = (el) => {
    if (el && !sectionsRef.current.includes(el)) {
      sectionsRef.current.push(el);
    }
  };

  return (
    <div className="home-container">
      <div className="scanlines"></div>

      {/* --- NEW: QUICK JUMP BUTTON --- */}
      <button className="quick-access-btn" onClick={() => onNavigate('canvas')}>
        WORKBENCH &gt;&gt;
      </button>

      {/* 1. HERO */}
      <section className="section" ref={addToRefs}>
        <div className="hero-content">
            <h1 className="retro-title">
                MASTER THE<br />
                <span className="neon-text">RL UNIVERSE</span>
            </h1>
            <p className="retro-subtitle">
                SCROLL TO INITIALIZE TRAINING...
            </p>
        </div>
        <div className="scroll-indicator">⬇</div>
      </section>

      {/* ... (Keep the rest of your sections exactly the same) ... */}
       {/* 2. CARTPOLE */}
      <section className="section showcase" ref={addToRefs}>
        <div className="content-box">
            <h2 className="pixel-header">LEVEL 01</h2>
            <h3 className="game-title">CARTPOLE</h3>
            <p className="pixel-desc">
                BALANCE THE POLE. FIGHT GRAVITY.
                <br/><br/><span style={{color:'#f1c40f'}}>STATUS: LOCKED</span>
            </p>
        </div>
        <div className="image-box">
             <div className="placeholder-img retro-border">
                [ IMG_NOT_FOUND ]
            </div>
        </div>
      </section>

      {/* 3. MOUNTAIN CAR */}
      <section className="section showcase reverse" ref={addToRefs}>
        <div className="image-box">
             <img src={mountainImg} className="showcase-img retro-border" alt="Mountain Car" />
        </div>
        <div className="content-box">
            <h2 className="pixel-header">LEVEL 02</h2>
            <h3 className="game-title">MOUNTAIN CAR</h3>
            <p className="pixel-desc">
                BUILD MOMENTUM. ESCAPE THE VALLEY.
                <br/><br/><span style={{color:'#f1c40f'}}>STATUS: READY</span>
            </p>
        </div>
      </section>

      {/* 4. FROZEN LAKE */}
      <section className="section showcase" ref={addToRefs}>
        <div className="content-box">
            <h2 className="pixel-header">LEVEL 03</h2>
            <h3 className="game-title">FROZEN LAKE</h3>
            <p className="pixel-desc">
                DON'T FALL IN. WATCH YOUR STEP.
                <br/><br/><span style={{color:'#f1c40f'}}>STATUS: READY</span>
            </p>
        </div>
        <div className="image-box">
             <img src={frozenImg} className="showcase-img retro-border" alt="Frozen Lake" />
        </div>
      </section>

      {/* 5. BREAKOUT */}
      <section className="section showcase reverse" ref={addToRefs}>
        <div className="image-box">
             <img src={breakoutImg} className="showcase-img retro-border" alt="Breakout" />
        </div>
        <div className="content-box">
            <h2 className="pixel-header">LEVEL 04</h2>
            <h3 className="game-title">BREAKOUT</h3>
            <p className="pixel-desc">
                SMASH BRICKS. MAXIMIZE SCORE.
                <br/><br/><span style={{color:'#f1c40f'}}>STATUS: EXPERT</span>
            </p>
        </div>
      </section>

      {/* 6. CTA */}
      <section className="section" ref={addToRefs}>
        <h2 className="pixel-header" style={{fontSize: '1.5rem'}}>READY PLAYER ONE?</h2>
        <button className="retro-btn" onClick={() => onNavigate('canvas')}>
            START GAME_
        </button>
      </section>

    </div>
  );
};

export default HomePage;
