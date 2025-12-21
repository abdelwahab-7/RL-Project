import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './FrozenLake.css'; 

const SOCKET_URL = "http://localhost:5001";

const FrozenLake = () => {
  const socketRef = useRef(null);
  
  const [isConnected, setIsConnected] = useState(false);
  const [grid, setGrid] = useState([]); // Stores the map layout
  const [agentPos, setAgentPos] = useState({ row: 0, col: 0 });
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);

  useEffect(() => {
    socketRef.current = io(SOCKET_URL);
    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => setIsConnected(false));
    
    // Receive Map Layout (S, F, H, G)
    socketRef.current.on('map_layout', (data) => {
      setGrid(data.grid);
    });

    socketRef.current.on('agent_move', (data) => {
      setAgentPos(data);
    });

    socketRef.current.on('update_stats', (data) => setStats(data));

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  const handleStart = () => { socketRef.current.emit('start_sim'); setIsRunning(true); };
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  // Helper to determine cell color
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
        <h1>❄️ DQN vs FrozenLake</h1>
        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'ONLINE' : 'OFFLINE'}
        </div>
      </div>

      <div className="game-wrapper-ice">
        {/* Render Grid */}
        <div className="ice-grid">
          {grid.map((rowStr, rowIndex) => (
            <div key={rowIndex} className="grid-row">
              {rowStr.map((cellChar, colIndex) => {
                const isAgentHere = agentPos.row === rowIndex && agentPos.col === colIndex;
                return (
                  <div key={colIndex} className={`grid-cell ${getCellClass(cellChar)}`}>
                    {cellChar === 'H' && <span className="icon">🕳️</span>}
                    {cellChar === 'G' && <span className="icon">🎁</span>}
                    {cellChar === 'S' && <span className="icon">🏠</span>}
                    
                    {/* The Agent */}
                    {isAgentHere && <div className="agent-penguin">🐧</div>}
                  </div>
                );
              })}
            </div>
          ))}
        </div>

        <div className="stats-panel-ice">
          <div className="stat-box">
            <span className="label">EPISODE</span>
            <span className="value">{stats.episode}</span>
          </div>
          <div className="stat-box">
            <span className="label">SCORE</span>
            <span className="value">{stats.score}</span>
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
    </div>
  );
};

export default FrozenLake;
