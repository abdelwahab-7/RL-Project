import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './SimpleBreakout.css'; 

const SOCKET_URL = "http://localhost:5001/breakout";

const SimpleBreakout = () => {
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
    brick: 1.0,
    paddle: 0.1,
    death: -10.0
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
    socketRef.current.on('dashboard_update', (data) => setDashboardImage(data.image));
    socketRef.current.on('render_frame', (data) => drawGame(data));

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

  const drawGame = (data) => {
    const canvas = canvasRef.current;
    if (!canvas || viewMode !== 'SIM') return; // Only draw in SIM mode
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    
    // Clear
    ctx.fillStyle = "#121212"; ctx.fillRect(0, 0, W, H);
    
    const scaleX = W; 
    const scaleY = H;

    // Paddle
    const pW = 0.2 * scaleX; 
    const pH = 0.02 * scaleY;
    const pX = data.paddle_x * scaleX;
    const pY = 0.92 * scaleY; 
    ctx.fillStyle = "#03a9f4";
    ctx.shadowBlur = 10; ctx.shadowColor = "#03a9f4";
    ctx.fillRect(pX, pY, pW, pH);
    ctx.shadowBlur = 0;

    // Ball
    const bX = data.ball.x * scaleX;
    const bY = data.ball.y * scaleY;
    const bR = 0.02 * scaleX;
    ctx.beginPath();
    ctx.arc(bX, bY, bR, 0, Math.PI*2);
    ctx.fillStyle = "#ffeb3b"; ctx.fill();

    // Bricks
    data.bricks.forEach(b => {
        ctx.fillStyle = "#f44336";
        ctx.fillRect(b.x * scaleX, b.y * scaleY, b.w * scaleX - 2, b.h * scaleY - 2);
    });
  };

  const handleStart = () => { 
      socketRef.current.emit('start_sim', { algo: algo }); 
      socketRef.current.emit('update_params', params); // Sync params on start
      setIsRunning(true); 
  };
  
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="breakout-container">
      <div className="header">
        <h1>🧱 Breakout: <span style={{color: '#007bff'}}>{algo.replace('_', ' ')}</span></h1>
        
        {/* --- VIEW TOGGLES --- */}
        <div className="view-toggles">
            <button className={`toggle-btn ${viewMode==='SIM'?'active':''}`} onClick={()=>setViewMode('SIM')}>🎮 Simulation</button>
            <button className={`toggle-btn ${viewMode==='ANALYTICS'?'active':''}`} onClick={()=>setViewMode('ANALYTICS')}>📊 Analytics</button>
        </div>

        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'ONLINE' : 'OFFLINE'}
        </div>
      </div>

      <div className="game-wrapper">
        
        {/* === VIEW 1: SIMULATION === */}
        {viewMode === 'SIM' && (
            <>
                <canvas ref={canvasRef} width={600} height={600} className="sim-canvas" />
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
                        <option value="DQN">Deep Q-Network (Neural Net)</option>
                        <option value="MC_FIRST">MC: First Visit</option>
                        <option value="MC_EVERY">MC: Every Visit</option>
                        <option value="TD_SARSA">TD: SARSA (On-Policy)</option>
                        <option value="TD_QLEARNING">TD: Q-Learning (Off-Policy)</option>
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
                    <label>Brick Reward</label>
                    <input type="number" step="1" name="brick" value={rewards.brick} onChange={handleRewardChange} />
                </div>

                <div className="input-group">
                    <label>Paddle Hit Reward</label>
                    <input type="number" step="0.1" name="paddle" value={rewards.paddle} onChange={handleRewardChange} />
                </div>

                <div className="input-group penalty-group">
                    <label>Death Penalty</label>
                    <input type="number" step="1" name="death" value={rewards.death} onChange={handleRewardChange} />
                </div>

                <div className="main-actions">
                    {!isRunning ? 
                       <button className="btn start" onClick={handleStart}>START GAME</button> : 
                       <button className="btn stop" onClick={handleStop}>STOP GAME</button>
                    }
                </div>
            </div>
        </div>
      </div>
    </div>
  );
};

export default SimpleBreakout;
