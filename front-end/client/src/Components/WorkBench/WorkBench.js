import React, { useState, useEffect, useRef } from 'react';
import io from 'socket.io-client';
import './WorkBench.css';

// Environments
import Breakout from '../Breakout/SimpleBreakout';
import FrozenLake from '../FrozenLake/FrozenLake';
import CartPole from '../CartPole/CartPole';     
import MountainCar from '../MountainCar/MountainCar'; 

const ALGO_CONFIGS = {
  'MC': [
    { id: 'gamma', label: 'DISCOUNT FACTOR (γ)', min: 0.8, max: 1.0, step: 0.01, default: 1.0 },
    { id: 'epsilon', label: 'EXPLORATION (ε)', min: 0.1, max: 1.0, step: 0.1, default: 1.0 },
    { id: 'episodes', label: 'TOTAL EPISODES', min: 100, max: 5000, step: 100, default: 1000 }
  ],
  'SARSA': [
    { id: 'alpha', label: 'LEARNING RATE (α)', min: 0.01, max: 0.5, step: 0.01, default: 0.1 },
    { id: 'gamma', label: 'DISCOUNT FACTOR (γ)', min: 0.8, max: 0.99, step: 0.01, default: 0.95 },
    { id: 'epsilon', label: 'EXPLORATION (ε)', min: 0.1, max: 1.0, step: 0.1, default: 1.0 }
  ],
  'QLearning': [
    { id: 'alpha', label: 'LEARNING RATE (α)', min: 0.01, max: 0.5, step: 0.01, default: 0.1 },
    { id: 'gamma', label: 'DISCOUNT FACTOR (γ)', min: 0.8, max: 0.99, step: 0.01, default: 0.95 },
    { id: 'epsilon', label: 'EXPLORATION (ε)', min: 0.1, max: 1.0, step: 0.1, default: 1.0 }
  ],
  'DQN': [
    { id: 'learningRate', label: 'LEARNING RATE (α)', min: 0.0001, max: 0.01, step: 0.0001, default: 0.001 },
    { id: 'gamma', label: 'DISCOUNT FACTOR (γ)', min: 0.8, max: 0.999, step: 0.001, default: 0.99 },
    { id: 'epsilon', label: 'EXPLORATION (ε)', min: 0.1, max: 1.0, step: 0.1, default: 1.0 },
    { id: 'batchSize', label: 'BATCH SIZE', min: 32, max: 128, step: 32, default: 64 }
  ]
};

const WorkBench = ({ onBack }) => {
  const [selectedEnv, setSelectedEnv] = useState('breakout');
  const [selectedAlgo, setSelectedAlgo] = useState('MC'); 
  const [isRunning, setIsRunning] = useState(false);
  const [showAnalytics, setShowAnalytics] = useState(false);
  const [params, setParams] = useState({});
  const socketRef = useRef(null);

  // Simple Telemetry State
  const [telemetry, setTelemetry] = useState({
    episode: 0,
    avg_reward: 0,
    epsilon: 0,
    dashboard_image: null // <--- The Python Image
  });

  useEffect(() => {
    socketRef.current = io('http://localhost:5001');

    socketRef.current.on('telemetry_update', (data) => {
        setTelemetry({
            episode: data.episode,
            avg_reward: data.avg_reward,
            epsilon: data.epsilon,
            dashboard_image: data.dashboard_image // Receive Image
        });
    });

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  useEffect(() => {
    const defaults = {};
    if(ALGO_CONFIGS[selectedAlgo]) {
        ALGO_CONFIGS[selectedAlgo].forEach(p => defaults[p.id] = p.default);
        setParams(defaults);
    }
  }, [selectedAlgo]);

  const handleParamChange = (e) => setParams({ ...params, [e.target.name]: e.target.value });

  const toggleSimulation = () => {
    if (isRunning) {
        socketRef.current.emit('stop_sim');
        setIsRunning(false);
    } else {
        const configPayload = { envId: selectedEnv, algoId: selectedAlgo, params: params };
        socketRef.current.emit('start_sim', configPayload);
        setIsRunning(true);
        // Clear old image on start
        setTelemetry(prev => ({...prev, dashboard_image: null, episode: 0}));
    }
  };

  return (
    <div className={`workbench-container ${showAnalytics ? 'split-view' : ''}`}>
      <header className="wb-header">
        <div className="wb-left">
            <button className="nav-btn" onClick={onBack}>EXIT LAB</button>
            <div className="status-indicator">
                <div className={`status-dot ${isRunning ? 'active' : ''}`}></div>
                <span>{isRunning ? 'ACTIVE' : 'STANDBY'}</span>
            </div>
        </div>
        <div className="wb-center">RL RESEARCH STATION <span className="version">v2.0</span></div>
        <div className="wb-right">
            <button className={`analytics-btn ${showAnalytics ? 'active' : ''}`} onClick={() => setShowAnalytics(!showAnalytics)}>
                {showAnalytics ? 'CLOSE STATS' : 'LIVE STATS'}
            </button>
        </div>
      </header>

      <div className="wb-body">
        <aside className="wb-sidebar">
            <section className="config-section">
                <h3>ENVIRONMENT</h3>
                <select value={selectedEnv} onChange={(e) => setSelectedEnv(e.target.value)} disabled={isRunning} className="modern-select">
                    <option value="frozenlake">Frozen Lake</option>
                    <option value="cartpole">CartPole Balance</option>
                    <option value="mountaincar">Mountain Car</option>
                </select>
            </section>
            <section className="config-section">
                <h3>ALGORITHM</h3>
                <select value={selectedAlgo} onChange={(e) => setSelectedAlgo(e.target.value)} disabled={isRunning} className="modern-select">
                    <option value="MC">Monte Carlo</option>
                    <option value="SARSA">SARSA</option>
                    <option value="QLearning">Q-Learning</option>
                    <option value="DQN">Deep Q-Network</option>
                </select>
            </section>
            <div className="divider"></div>
            <section className="params-section">
                <h3>CONFIGURATION</h3>
                <div className="params-grid">
                    {ALGO_CONFIGS[selectedAlgo] && ALGO_CONFIGS[selectedAlgo].map((config) => (
                        <div key={config.id} className="param-item">
                            <div className="param-header">
                                <label>{config.label}</label>
                                <span className="param-val">{params[config.id]}</span>
                            </div>
                            <input type="range" name={config.id} min={config.min} max={config.max} step={config.step}
                                value={params[config.id] || config.default} onChange={handleParamChange} disabled={isRunning} />
                        </div>
                    ))}
                </div>
            </section>
            <button className={`action-btn ${isRunning ? 'stop' : 'start'}`} onClick={toggleSimulation}>
                {isRunning ? 'TERMINATE PROCESS' : 'INITIALIZE AGENT'}
            </button>
        </aside>

        <main className="wb-stage">
            <div className="game-wrapper">
                {selectedEnv === 'frozenlake' && <FrozenLake socket={socketRef.current} />}
                {selectedEnv === 'cartpole' && <CartPole socket={socketRef.current} />}
                {selectedEnv === 'mountaincar' && <MountainCar socket={socketRef.current} />}
            </div>
        </main>

        <aside className={`wb-analytics ${showAnalytics ? 'open' : ''}`}>
            <div className="analytics-content">
                <h3>REAL-TIME TELEMETRY</h3>
                
                {/* PYTHON GENERATED DASHBOARD */}
                <div className="chart-box" style={{height: '300px', display: 'flex', alignItems: 'center', justifyContent: 'center'}}>
                    {telemetry.dashboard_image ? (
                        <img 
                            src={`data:image/png;base64,${telemetry.dashboard_image}`} 
                            alt="Live Dashboard" 
                            style={{width: '100%', borderRadius: '8px', border: '1px solid #333'}} 
                        />
                    ) : (
                        <div style={{color: '#666'}}>Awaiting Telemetry...</div>
                    )}
                </div>

                <div className="stats-grid">
                    <div className="stat-box">
                        <label>EPISODE</label>
                        <span className="val">{telemetry.episode}</span>
                    </div>
                    <div className="stat-box">
                        <label>LAST REWARD</label>
                        <span className="val good">{telemetry.avg_reward.toFixed(1)}</span>
                    </div>
                    <div className="stat-box">
                        <label>EPSILON</label>
                        <span className="val warn">{telemetry.epsilon}</span>
                    </div>
                </div>
            </div>
        </aside>
      </div>
    </div>
  );
};

export default WorkBench;
