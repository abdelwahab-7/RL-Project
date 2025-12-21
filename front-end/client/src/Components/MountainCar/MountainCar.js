import React, { useEffect, useRef, useState } from 'react';
import io from 'socket.io-client';
import './MountainCar.css'; 

const SOCKET_URL = "http://localhost:5001";

const MountainCar = () => {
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
    socketRef.current.on('render_frame', (data) => drawMountainCar(data));

    return () => { if (socketRef.current) socketRef.current.disconnect(); };
  }, []);

  const drawMountainCar = (data) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const W = canvas.width;
    const H = canvas.height;
    
    // SCALE: MountainCar pos is approx -1.2 to 0.6
    // We map this to the canvas width (0 to W)
    const minX = -1.2;
    const maxX = 0.6;
    const scaleX = W / (maxX - minX);
    const scaleY = 100; // Height scale
    const offsetY = H / 2 + 50; // Shift down

    // Helper: Calculate Y based on X (Mountain Formula: sin(3x))
    const getMountainY = (x_val) => {
        return Math.sin(3 * x_val) * scaleY * -1 + offsetY;
    };

    ctx.clearRect(0, 0, W, H);

    // 1. Draw The Mountain Curve
    ctx.beginPath();
    ctx.strokeStyle = "#333";
    ctx.lineWidth = 2;
    for (let x_sim = minX; x_sim <= maxX; x_sim += 0.01) {
        const px = (x_sim - minX) * scaleX;
        const py = getMountainY(x_sim);
        if (x_sim === minX) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // 2. Draw The Flag (Goal)
    const goalX = (0.5 - minX) * scaleX;
    const goalY = getMountainY(0.5);
    ctx.beginPath();
    ctx.moveTo(goalX, goalY);
    ctx.lineTo(goalX, goalY - 50);
    ctx.strokeStyle = "#27ae60"; // Green Pole
    ctx.lineWidth = 4;
    ctx.stroke();
    // Flag Triangle
    ctx.beginPath();
    ctx.moveTo(goalX, goalY - 50);
    ctx.lineTo(goalX + 20, goalY - 40);
    ctx.lineTo(goalX, goalY - 30);
    ctx.fillStyle = "#e74c3c"; // Red Flag
    ctx.fill();

    // 3. Draw The Car
    const carSimX = data.x;
    const carCanvasX = (carSimX - minX) * scaleX;
    const carCanvasY = getMountainY(carSimX);

    // Calculate Slope for Rotation
    // Derivative of sin(3x) is 3cos(3x)
    const slope = 3 * Math.cos(3 * carSimX);
    const angle = Math.atan(slope);

    ctx.save();
    ctx.translate(carCanvasX, carCanvasY);
    ctx.rotate(-angle); // Rotate to match hill
    
    // Car Body
    ctx.fillStyle = "#2980b9";
    ctx.fillRect(-15, -10, 30, 15);
    
    // Car Wheels
    ctx.fillStyle = "black";
    ctx.beginPath(); ctx.arc(-10, 5, 4, 0, Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.arc(10, 5, 4, 0, Math.PI*2); ctx.fill();
    
    ctx.restore();
  };

  const handleStart = () => { socketRef.current.emit('start_sim'); setIsRunning(true); };
  const handleStop = () => { socketRef.current.emit('stop_sim'); setIsRunning(false); };

  return (
    <div className="mountain-container">
      <div className="header">
        <h1>🏔️ DQN vs MountainCar</h1>
        <div className={`status-badge ${isConnected ? 'online' : 'offline'}`}>
          {isConnected ? 'ONLINE' : 'OFFLINE'}
        </div>
      </div>

      <div className="game-wrapper">
        <canvas ref={canvasRef} width={800} height={400} className="sim-canvas" />
        <div className="stats-panel">
          <div className="stat-box">
            <span className="label">EPISODE</span>
            <span className="value">{stats.episode}</span>
          </div>
          <div className="stat-box">
            <span className="label">REWARD</span>
            <span className="value">{stats.score}</span>
          </div>
        </div>
      </div>

      <div className="controls">
        {!isRunning ? (
          <button className="btn start" onClick={handleStart}>START ENGINE</button>
        ) : (
          <button className="btn stop" onClick={handleStop}>STOP ENGINE</button>
        )}
      </div>
    </div>
  );
};

export default MountainCar;
