import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './FrozenLake.css'; 

const SOCKET_URL = "http://localhost:5001/frozenlake";

const FrozenLake = () => {
  const socketRef = useRef(null);
  const [viewMode, setViewMode] = useState('SIM'); // 'SIM' or 'ANALYTICS'
  const [isConnected, setIsConnected] = useState(false);
  const [grid, setGrid] = useState([]); 
  const [agentPos, setAgentPos] = useState({ row: 0, col: 0 });
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);
  const [dashboardImage, setDashboardImage] = useState(null);
  const [algo, setAlgo] = useState('DQN');
  const [rewards, setRewards] = useState({ step_penalty: -0.01, hole_penalty: -5.0, goal_reward: 20.0 });
  const [params, setParams] = useState({ alpha: 0.1, gamma: 0.99, epsilon: 1.0 });

  useEffect(() => {
    socketRef.current = io(SOCKET_URL);
    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => { setIsConnected(false); setIsRunning(false); });
    socketRef.current.on('map_layout', (data) => setGrid(data.grid));
    socketRef.current.on('agent_move', (data) => setAgentPos(data));
    socketRef.current.on('update_stats', (data) => setStats(data));
    socketRef.current.on('dashboard_update', (data) => setDashboardImage(data.image));

    return () => { 
        if(socketRef.current) { socketRef.current.emit('stop_sim'); socketRef.current.disconnect(); }
    };
  }, []);

  const handleRewardChange = (e) => {
    const val = parseFloat(e.target.value);
    setRewards({ ...rewards, [e.target.name]: val });
    socketRef.current.emit('update_rewards', { ...rewards, [e.target.name]: val });
  };

  const handleParamChange = (e) => {
    const val = parseFloat(e.target.value);
    setParams({ ...params, [e.target.name]: val });
    socketRef.current.emit('update_params', { ...params, [e.target.name]: val });
  };

  const handleStart = () => { 
      socketRef.current.emit('start_sim', { algo: algo }); 
      socketRef.current.emit('update_params', params);
      setIsRunning(true); 
  };
  
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="frozen-container">
      <div className="header">
        <h1>❄️ Frozen Lake: <span style={{color: '#007bff'}}>{algo.replace('_', ' ')}</span></h1>
        
        {/* --- VIEW TOGGLE BUTTONS --- */}
        <div className="view-toggles">
            <button className={`toggle-btn ${viewMode==='SIM'?'active':''}`} onClick={()=>setViewMode('SIM')}>🎮 Simulation</button>
            <button className={`toggle-btn ${viewMode==='ANALYTICS'?'active':''}`} onClick={()=>setViewMode('ANALYTICS')}>📊 Analytics</button>
        </div>

        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>{isConnected ? 'ONLINE' : 'OFFLINE'}</div>
      </div>

      <div className="game-wrapper">
        
        {/* === VIEW 1: SIMULATION === */}
        {viewMode === 'SIM' && (
            <>
                <div className="ice-grid">
                  {grid.map((rowArr, r) => (
                    <div key={r} className="grid-row">
                      {rowArr.map((c, col) => {
                        const isHere = agentPos.row === r && agentPos.col === col;
                        let cls = 'cell-frozen';
                        if(c==='S') cls='cell-start'; if(c==='H') cls='cell-hole'; if(c==='G') cls='cell-goal';
                        return (
                          <div key={col} className={`grid-cell ${cls}`}>
                            {c==='H' && '🕳️'} {c==='G' && '🎁'} {c==='S' && '🏠'}
                            {isHere && <div className="agent-penguin">🐧</div>}
                          </div>
                        );
                      })}
                    </div>
                  ))}
                </div>
                
                {/* Stats Overlay */}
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
                    <img src={`data:image/png;base64,${dashboardImage}`} className="full-dash-img" alt="Realtime Analytics" /> 
                    : <div className="loading-text">Collecting Training Data...</div>
                }
            </div>
        )}

        {/* === CONTROLS (Always Visible) === */}
        <div className="control-panel">
            <div className="panel-col">
                <h3>Brain Configuration</h3>
                <div className="input-group">
                    <label>Strategy</label>
                    <select value={algo} onChange={(e)=>setAlgo(e.target.value)} disabled={isRunning}>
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
                    <label>Gamma: {params.gamma}</label>
                    <input type="range" min="0.1" max="1.0" step="0.01" name="gamma" value={params.gamma} onChange={handleParamChange} />
                </div>
                <div className="input-group">
                    <label>Epsilon: {params.epsilon}</label>
                    <input type="range" min="0.0" max="1.0" step="0.05" name="epsilon" value={params.epsilon} onChange={handleParamChange} />
                </div>
            </div>
            
            <div className="panel-col">
                <h3>Rewards</h3>
                <div className="input-group"><label>Step Cost</label><input type="number" name="step_penalty" value={rewards.step_penalty} onChange={handleRewardChange}/></div>
                <div className="input-group"><label>Hole Penalty</label><input type="number" name="hole_penalty" value={rewards.hole_penalty} onChange={handleRewardChange}/></div>
                <div className="input-group"><label>Goal Reward</label><input type="number" name="goal_reward" value={rewards.goal_reward} onChange={handleRewardChange}/></div>
                
                <div className="main-actions">
                    {!isRunning ? 
                        <button className="btn start" onClick={handleStart}>START</button> : 
                        <button className="btn stop" onClick={handleStop}>STOP</button>
                    }
                </div>
            </div>
        </div>
      </div>
    </div>
  );
};
export default FrozenLake;
