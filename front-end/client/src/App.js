import React from 'react';
import './App.css'; 
import CartPole from './Components/CartPole/CartPole';
import MountainCar from './Components/MountainCar/MountainCar';
import FrozenLake from './Components/FrozenLake/FrozenLake'
import SimpleBreakout from './Components/Breakout/SimpleBreakout'

function App() {
  return (
    <div className="App">
    {/* <CartPole />  <-- Comment this out */}
    {/*<MountainCar /> */ }
    {/*<FrozenLake />*/}
    {<SimpleBreakout/>}
    </div>
  );
}

export default App;
