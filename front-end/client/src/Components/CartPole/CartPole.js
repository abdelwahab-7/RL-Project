import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './CartPole.css'; 

const SOCKET_URL = "http://localhost:5001/cartpole";

const CartPole = () => {
  const canvasRef = useRef(null);
  const socketRef = useRef(null);
  
  // --- View Mode State ---
  const [viewMode, setViewMode] = useState('SIM'); // 'SIM' or 'ANALYTICS'

  const [isConnected, setIsConnected] = useState(false);
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);
  const [dashboardImage, setDashboardImage] = useState(null);
  const [algo, setAlgo] = useState('DQN');

  // Rewards State
  const [rewards, setRewards] = useState({
    angle: 1.0,
    pos: 1.0,
    fail: -10.0
  });

  // --- Hyperparameters State ---
  const [params, setParams] = useState({
    alpha: 0.1,    // Learning Rate
    gamma: 0.99,   // Discount Factor
    epsilon: 1.0   // Exploration Rate
  });

  useEffect(() => {
    socketRef.current = io(SOCKET_URL);
    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => { setIsConnected(false); setIsRunning(false); });
    socketRef.current.on('update_stats', (data) => setStats(data));
    socketRef.current.on('render_frame', (data) => drawCartPole(data));
    socketRef.current.on('dashboard_update', (data) => setDashboardImage(data.image));

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  const handleRewardChange = (e) => {
    const { name, value } = e.target;
    const val = value === '' ? 0.0 : parseFloat(value);
    const newRewards = { ...rewards, [name]: val };
    setRewards(newRewards);
    if (!isNaN(val) && socketRef.current) {
      socketRef.current.emit('update_rewards', newRewards);
    }
  };

  const handleParamChange = (e) => {
    const { name, value } = e.target;
    const val = parseFloat(value);
    const newParams = { ...params, [name]: val };
    setParams(newParams);
    if (!isNaN(val) && socketRef.current) {
        socketRef.current.emit('update_params', newParams);
    }
  };

  const drawCartPole = (data) => {
    const canvas = canvasRef.current;
    if (!canvas || viewMode !== 'SIM') return; // Only draw in SIM mode
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const groundY = H - 50;
    const scale = 100; 
    
    ctx.clearRect(0, 0, W, H);

    // Ground
    ctx.beginPath();
    ctx.moveTo(0, groundY);
    ctx.lineTo(W, groundY);
    ctx.strokeStyle = "#333333"; 
    ctx.lineWidth = 2;
    ctx.stroke();

    const centerX = W / 2;
    const cartX = centerX + (data.x * scale);
    const cartW = 60;
    const cartH = 30;
    const poleLen = 120;
    const tipX = cartX + Math.sin(data.theta) * poleLen;
    const tipY = groundY - Math.cos(data.theta) * poleLen;

    // Cart
    ctx.fillStyle = "#2c3e50"; 
    ctx.fillRect(cartX - cartW / 2, groundY - cartH, cartW, cartH);

    // Pole
    const instability = Math.abs(data.theta) * 5; 
    ctx.strokeStyle = `rgba(231, 76, 60, ${0.5 + instability})`; 
    ctx.beginPath();
    ctx.moveTo(cartX, groundY - cartH);
    ctx.lineTo(tipX, tipY);
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.stroke();

    // Joint
    ctx.beginPath();
    ctx.arc(cartX, groundY - cartH, 5, 0, 2 * Math.PI);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = "#333";
    ctx.lineWidth = 1;
    ctx.stroke();
  };

  const handleStart = () => { 
      socketRef.current.emit('start_sim', { algo: algo }); 
      socketRef.current.emit('update_params', params);
      setIsRunning(true); 
  };
  
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="cartpole-container">
      <div className="header">
        <h1>⚖️ CartPole: <span style={{color: '#007bff'}}>{algo.replace('_', ' ')}</span></h1>
        
        {/* --- VIEW TOGGLES --- */}
        <div className="view-toggles">
            <button className={`toggle-btn ${viewMode==='SIM'?'active':''}`} onClick={()=>setViewMode('SIM')}>🎮 Simulation</button>
            <button className={`toggle-btn ${viewMode==='ANALYTICS'?'active':''}`} onClick={()=>setViewMode('ANALYTICS')}>📊 Analytics</button>
        </div>

        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'SYSTEM ONLINE' : 'DISCONNECTED'}
        </div>
      </div>

      <div className="game-wrapper">
        
        {/* === VIEW 1: SIMULATION === */}
        {viewMode === 'SIM' && (
            <>
                <canvas ref={canvasRef} width={800} height={400} className="sim-canvas" />
                <div className="canvas-overlay">
                    <div className="overlay-box"><span className="label">EPISODE</span><span className="val">{stats.episode}</span></div>
                    <div className="overlay-box"><span className="label">SCORE</span><span className="val">{stats.score}</span></div>
                </div>
            </>
        )}

        {/* === VIEW 2: ANALYTICS === */}
        {viewMode === 'ANALYTICS' && (
            <div className="analytics-view">
                {dashboardImage ? 
                    <img src={`data:image/png;base64,${dashboardImage}`} className="full-dash-img" alt="Analytics Dashboard" /> 
                    : <div className="loading-text">Collecting Training Data...</div>
                }
            </div>
        )}

        {/* === CONTROL PANEL (Split Layout) === */}
        <div className="control-panel">
            
            {/* COLUMN 1: BRAIN CONFIG */}
            <div className="panel-col">
                <h3>Brain Configuration</h3>
                <div className="input-group" style={{width: '100%'}}>
                    <label className="brain-label">🧠 AI Strategy</label>
                    <select value={algo} onChange={(e) => setAlgo(e.target.value)} disabled={isRunning}>
                        <option value="DQN">Deep Q-Network</option>
                        <option value="MC_FIRST">MC: First Visit</option>
                        <option value="MC_EVERY">MC: Every Visit</option>
                        <option value="TD_SARSA">TD: SARSA</option>
                        <option value="TD_QLEARNING">TD: Q-Learning</option>
                    </select>
                </div>

                <div className="input-group">
                    <label>Alpha (LR): {params.alpha}</label>
                    <input type="range" min="0.01" max="1.0" step="0.01" name="alpha" value={params.alpha} onChange={handleParamChange} />
                </div>
                
                <div className="input-group">
                    <label>Gamma (Discount): {params.gamma}</label>
                    <input type="range" min="0.1" max="1.0" step="0.01" name="gamma" value={params.gamma} onChange={handleParamChange} />
                </div>

                <div className="input-group">
                    <label>Epsilon (Exploration): {params.epsilon}</label>
                    <input type="range" min="0.0" max="1.0" step="0.05" name="epsilon" value={params.epsilon} onChange={handleParamChange} />
                </div>
            </div>

            {/* COLUMN 2: REWARDS */}
            <div className="panel-col">
                <h3>Rewards</h3>
                <div className="input-group">
                    <label>Stability Reward</label>
                    <input type="number" step="0.1" name="angle" value={rewards.angle} onChange={handleRewardChange} />
                </div>

                <div className="input-group">
                    <label>Center Bonus</label>
                    <input type="number" step="0.1" name="pos" value={rewards.pos} onChange={handleRewardChange} />
                </div>

                <div className="input-group penalty-group">
                    <label>Failure Cost</label>
                    <input type="number" step="1" name="fail" value={rewards.fail} onChange={handleRewardChange} />
                </div>

                <div className="main-actions">
                    {!isRunning ? 
                        <button className="btn start" onClick={handleStart}>INITIALIZE</button> : 
                        <button className="btn stop" onClick={handleStop}>ABORT</button>
                    }
                </div>
            </div>
        </div>
      </div>
    </div>
  );
};

export default CartPole;
