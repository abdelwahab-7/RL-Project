import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './FrozenLake.css'; 

const SOCKET_URL = "http://localhost:5001/frozenlake";

const FrozenLake = () => {
  const socketRef = useRef(null);
  
  const [isConnected, setIsConnected] = useState(false);
  const [grid, setGrid] = useState([]); 
  const [agentPos, setAgentPos] = useState({ row: 0, col: 0 });
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);
  const [dashboardImage, setDashboardImage] = useState(null);

  // --- NEW: Algorithm Selection State ---
  // Default to 'DQN' since that's your main file
  const [algo, setAlgo] = useState('DQN');

  // Rewards Configuration
  const [rewards, setRewards] = useState({
    step_penalty: -0.01,
    hole_penalty: -5.0,
    goal_reward: 20.0
  });

  useEffect(() => {
    socketRef.current = io(SOCKET_URL);
    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => { setIsConnected(false); setIsRunning(false); });
    
    socketRef.current.on('map_layout', (data) => setGrid(data.grid));
    socketRef.current.on('agent_move', (data) => setAgentPos(data));
    socketRef.current.on('update_stats', (data) => setStats(data));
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

  const handleStart = () => { 
      // --- UPDATE: Send the selected Algo to the server ---
      socketRef.current.emit('start_sim', { algo: algo }); 
      setIsRunning(true); 
  };
  
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  // Helper for Cell Styling
  const getCellClass = (cellType) => {
    switch(cellType) {
      case 'S': return 'cell-start';
      case 'F': return 'cell-frozen';
      case 'H': return 'cell-hole';
      case 'G': return 'cell-goal';
      default: return 'cell-frozen';
    }
  };

  return (
    <div className="frozen-container">
      <div className="header">
        {/* Dynamic Title based on selection */}
        <h1>❄️ {algo.replace('_', ' ')} vs FrozenLake</h1>
        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'ONLINE' : 'OFFLINE'}
        </div>
      </div>

      <div className="game-wrapper">
        
        {/* --- 1. THE GRID MAP --- */}
        <div className="ice-grid">
          {grid.map((rowArr, rowIndex) => (
            <div key={rowIndex} className="grid-row">
              {rowArr.map((cellChar, colIndex) => {
                const isAgentHere = agentPos.row === rowIndex && agentPos.col === colIndex;
                return (
                  <div key={colIndex} className={`grid-cell ${getCellClass(cellChar)}`}>
                    {cellChar === 'H' && <span className="icon">🕳️</span>}
                    {cellChar === 'G' && <span className="icon">🎁</span>}
                    {cellChar === 'S' && <span className="icon">🏠</span>}
                    {isAgentHere && <div className="agent-penguin">🐧</div>}
                  </div>
                );
              })}
            </div>
          ))}
        </div>

        {/* --- 2. OVERLAY STATS --- */}
        <div className="canvas-overlay">
            <div className="overlay-box">
                <span className="label">EPISODE</span>
                <span className="val">{stats.episode}</span>
            </div>
            <div className="overlay-box">
                <span className="label">SCORE</span>
                <span className="val">{stats.score}</span>
            </div>
        </div>

        {/* --- 3. CONTROL PANEL --- */}
        <div className="control-panel">
            <h3>Configuration</h3>

            {/* --- NEW: ALGORITHM SELECTOR --- */}
            <div className="input-group" style={{width: '100%', marginBottom: '15px'}}>
                <label style={{color: '#4fc3f7'}}>🧠 AI Strategy</label>
                <select 
                    value={algo} 
                    onChange={(e) => setAlgo(e.target.value)}
                    disabled={isRunning}
                    style={{
                        padding: '12px', 
                        background: '#333', 
                        color: 'white', 
                        border: '1px solid #555',
                        borderRadius: '4px',
                        fontSize: '1rem',
                        fontFamily: 'monospace',
                        cursor: isRunning ? 'not-allowed' : 'pointer'
                    }}
                >
                    <option value="DQN">Deep Q-Network (Neural Net)</option>
                    <option value="MC_FIRST">MC: First Visit Control</option>
                    <option value="MC_EVERY">MC: Every Visit Control</option>
                    <option value="TD_SARSA">TD: SARSA (On-Policy)</option>
                    <option value="TD_QLEARNING">TD: Q-Learning (Off-Policy)</option>
                </select>
            </div>

            {/* Reward Inputs */}
            <div className="input-group penalty-group">
                <label>Step Penalty</label>
                <input 
                    type="number" step="0.01" max="0" 
                    name="step_penalty" 
                    value={rewards.step_penalty} 
                    onChange={handleRewardChange} 
                />
            </div>

            <div className="input-group penalty-group">
                <label>Hole Penalty</label>
                <input 
                    type="number" step="1" max="0"
                    name="hole_penalty" 
                    value={rewards.hole_penalty} 
                    onChange={handleRewardChange} 
                />
            </div>

            <div className="input-group goal-group">
                <label>Goal Reward</label>
                <input 
                    type="number" step="1" 
                    name="goal_reward" 
                    value={rewards.goal_reward} 
                    onChange={handleRewardChange} 
                />
            </div>
        </div>
      </div>

      <div className="controls">
        {!isRunning ? (
          <button className="btn start" onClick={handleStart}>START MISSION</button>
        ) : (
          <button className="btn stop" onClick={handleStop}>ABORT MISSION</button>
        )}
      </div>

      {/* --- 4. DASHBOARD --- */}
      <div className="dashboard-section">
          {dashboardImage ? (
              <img src={`data:image/png;base64,${dashboardImage}`} alt="Dashboard" className="dash-img"/>
          ) : (
             <div style={{color:'#666'}}>Dashboard Initializing...</div>
          )}
      </div>
    </div>
  );
};

export default FrozenLake;
