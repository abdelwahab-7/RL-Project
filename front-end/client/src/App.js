import React, { useEffect, useState } from 'react';
import io from 'socket.io-client';

const socket = io('http://localhost:5001', { transports: ['websocket'] });
const TILE_SIZE = 80; 

export default function App() {
  const [agentPos, setAgentPos] = useState({ x: 0, y: 0 });
  const [stats, setStats] = useState({ values: [], policy: [], episode: 0 });
  const [gridMap, setGridMap] = useState([]); // Store the map layout
  const [isConnected, setIsConnected] = useState(false);

  useEffect(() => {
    socket.on('connect', () => setIsConnected(true));
    
    // Receive the map once at start
    socket.on('map_data', (data) => {
      setGridMap(data.grid);
    });

    socket.on('agent_move', (pos) => setAgentPos(pos));
    socket.on('update_stats', (data) => setStats(data));

    return () => socket.off();
  }, []);

  // Helper to determine cell color
  const getCellColor = (x, y, value) => {
    const cellType = gridMap[y]?.[x];
    if (cellType === 1) return '#2d3436'; // Wall (Dark Grey)
    if (cellType === 2) return '#00b894'; // Goal (Teal)
    
    // Heatmap for open space
    const intensity = Math.min(255, Math.max(0, (value + 20) * 8));
    return `rgba(100, 200, 100, ${intensity/255})`;
  };

  return (
    <div style={styles.container}>
      <h1>MC Control with Obstacles</h1>
      <div style={styles.status}>
        {isConnected ? "🟢 Connected" : "🔴 Disconnected"} | Episode: {stats.episode}
      </div>

      <div style={styles.controls}>
        <button onClick={() => socket.emit('start_sim')} style={styles.btn}>Start Training</button>
        <button onClick={() => socket.emit('stop_sim')} style={styles.btnStop}>Stop</button>
      </div>

      {gridMap.length > 0 && (
        <div style={{...styles.gridWorld, width: TILE_SIZE * 5, height: TILE_SIZE * 5}}>
          
          {/* Render Grid Cells */}
          {gridMap.map((row, y) => (
            row.map((cellType, x) => {
              const value = stats.values[y]?.[x] || 0;
              const arrow = stats.policy[y]?.[x] || "";
              const isWall = cellType === 1;
              const isGoal = cellType === 2;

              return (
                <div key={`${x}-${y}`} style={{
                  ...styles.cell,
                  left: x * TILE_SIZE,
                  top: y * TILE_SIZE,
                  backgroundColor: getCellColor(x, y, value),
                  border: isWall ? 'none' : '1px solid #ccc'
                }}>
                  {/* Show Value & Arrow only if not a wall or goal */}
                  {!isWall && !isGoal && (
                    <>
                      <span style={styles.valueText}>{value}</span>
                      <span style={styles.arrowText}>{arrow}</span>
                    </>
                  )}
                  {isGoal && <span style={{fontSize:'30px'}}>🏁</span>}
                </div>
              );
            })
          ))}

          {/* The Moving Agent */}
          <div style={{
            ...styles.agent,
            left: agentPos.x * TILE_SIZE,
            top: agentPos.y * TILE_SIZE,
          }}>
            🤖
          </div>

        </div>
      )}
    </div>
  );
}

const styles = {
  container: { textAlign: 'center', fontFamily: 'Arial, sans-serif', padding: '20px' },
  status: { marginBottom: '10px', fontSize: '18px', fontWeight: 'bold', color: '#555' },
  controls: { marginBottom: '20px' },
  btn: { padding: '10px 20px', fontSize: '16px', background: '#0984e3', color: '#fff', border: 'none', borderRadius: '5px', cursor: 'pointer', marginRight: '10px' },
  btnStop: { padding: '10px 20px', fontSize: '16px', background: '#d63031', color: '#fff', border: 'none', borderRadius: '5px', cursor: 'pointer' },
  
  gridWorld: {
    position: 'relative', margin: '0 auto', border: '4px solid #333', backgroundColor: '#eee',
    boxShadow: '0 10px 20px rgba(0,0,0,0.19), 0 6px 6px rgba(0,0,0,0.23)'
  },
  cell: {
    position: 'absolute', width: TILE_SIZE, height: TILE_SIZE,
    display: 'flex', flexDirection: 'column',
    alignItems: 'center', justifyContent: 'center', boxSizing: 'border-box',
    transition: 'background-color 0.2s ease'
  },
  valueText: { fontSize: '14px', color: '#333', fontWeight: 'bold' },
  arrowText: { fontSize: '28px', color: '#000', fontWeight: 'bold', marginTop: '-8px' },
  
  agent: {
    position: 'absolute', width: TILE_SIZE, height: TILE_SIZE,
    fontSize: '50px', display: 'flex', alignItems: 'center', justifyContent: 'center',
    zIndex: 10, transition: 'all 0.05s linear',
    filter: 'drop-shadow(0 0 5px rgba(0,0,0,0.5))'
  }
};
