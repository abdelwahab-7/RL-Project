import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './SimpleBreakout.css'; 

const SOCKET_URL = "http://localhost:5001";

const Breakout = () => {
  const canvasRef = useRef(null);
  const socketRef = useRef(null);
  
  const [isConnected, setIsConnected] = useState(false);
  const [stats, setStats] = useState({ episode: 0, score: 0 });
  const [isRunning, setIsRunning] = useState(false);

  useEffect(() => {
    socketRef.current = io(SOCKET_URL);
    socketRef.current.on('connect', () => setIsConnected(true));
    socketRef.current.on('disconnect', () => { setIsConnected(false); setIsRunning(false); });
    socketRef.current.on('update_stats', (data) => setStats(data));
    socketRef.current.on('render_frame', (data) => drawGame(data));

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  const drawGame = (data) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;

    // Clear Screen (Dark Background)
    ctx.fillStyle = "#222";
    ctx.fillRect(0, 0, W, H);

    // 1. Draw Paddle
    // paddle_x is 0.0 to 1.0. Paddle Width is 0.2
    const paddleW = 0.2 * W;
    const paddleH = 15;
    const paddleX = data.paddle_x * W;
    const paddleY = H - 20; // Fixed height at bottom
    
    ctx.fillStyle = "#3498db"; // Blue Paddle
    ctx.shadowBlur = 10;
    ctx.shadowColor = "#3498db";
    ctx.fillRect(paddleX, paddleY, paddleW, paddleH);
    ctx.shadowBlur = 0;

    // 2. Draw Ball
    const ballX = data.ball.x * W;
    const ballY = data.ball.y * H;
    const ballRadius = 8;
    
    ctx.beginPath();
    ctx.arc(ballX, ballY, ballRadius, 0, Math.PI * 2);
    ctx.fillStyle = "#e74c3c"; // Red Ball
    ctx.fill();

    // 3. Draw Bricks
    data.bricks.forEach(brick => {
        const bx = brick.x * W;
        const by = brick.y * H;
        const bw = brick.w * W - 2; // -2 for gap
        const bh = brick.h * H - 2;
        
        ctx.fillStyle = "#f1c40f"; // Yellow Bricks
        ctx.fillRect(bx, by, bw, bh);
    });
  };

  const handleStart = () => { socketRef.current.emit('start_sim'); setIsRunning(true); };
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="breakout-container">
      <div className="header">
        <h1>🧱 DQN vs Breakout</h1>
        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'ONLINE' : 'OFFLINE'}
        </div>
      </div>

      <div className="game-wrapper-arcade">
        <canvas ref={canvasRef} width={600} height={500} className="arcade-canvas" />
        <div className="stats-panel-arcade">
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
          <button className="btn start" onClick={handleStart}>INSERT COIN (START)</button>
        ) : (
          <button className="btn stop" onClick={handleStop}>GAME OVER (STOP)</button>
        )}
      </div>
    </div>
  );
};

export default Breakout;
