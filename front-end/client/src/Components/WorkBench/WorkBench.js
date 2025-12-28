import React, { useState } from 'react';
import FrozenLake from '../FrozenLake/FrozenLake';
import MountainCar from '../MountainCar/MountainCar';
import CartPole from '../CartPole/CartPole';
import SimpleBreakout from '../Breakout/SimpleBreakout';
import './WorkBench.css';

const WorkBench = () => {
  const [activeTab, setActiveTab] = useState('frozenlake');

  return (
    <div className="workbench-container">
      
      {/* --- SIDEBAR NAVIGATION --- */}
      <div className="sidebar">
        <div className="logo-area">
          <h2>🧠 RL STUDIO</h2>
          <p>Master Control</p>
        </div>

        <nav className="nav-menu">
          <button 
            className={`nav-item ${activeTab === 'frozenlake' ? 'active' : ''}`}
            onClick={() => setActiveTab('frozenlake')}
          >
            <span className="icon">❄️</span> Frozen Lake
          </button>
          
          <button 
            className={`nav-item ${activeTab === 'mountaincar' ? 'active' : ''}`}
            onClick={() => setActiveTab('mountaincar')}
          >
            <span className="icon">🏔️</span> Mountain Car
          </button>

          <button 
            className={`nav-item ${activeTab === 'cartpole' ? 'active' : ''}`}
            onClick={() => setActiveTab('cartpole')}
          >
             <span className="icon">⚖️</span> Cart Pole
          </button>

          <button 
            className={`nav-item ${activeTab === 'breakout' ? 'active' : ''}`}
            onClick={() => setActiveTab('breakout')}
          >
             <span className="icon">🧱</span> Breakout
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="status-indicator online">
            <span className="dot"></span> System Ready
          </div>
          <div className="version-tag">v2.4.0</div>
        </div>
      </div>

      {/* --- MAIN STAGE (Where Games Render) --- */}
      <div className="main-stage">
        <div className="stage-content">
            {activeTab === 'frozenlake' && <FrozenLake />}
            {activeTab === 'mountaincar' && <MountainCar />}
            {activeTab === 'cartpole' && <CartPole />}
            {activeTab === 'breakout' && <SimpleBreakout />}
        </div>
      </div>
    </div>
  );
};

export default WorkBench;
