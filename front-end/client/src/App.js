import React from 'react';
import './App.css'; 
import CartPole from './Components/CartPole/CartPole';
import MountainCar from './Components/MountainCar/MountainCar';
import FrozenLake from './Components/FrozenLake/FrozenLake'
import Breakout from './Components/Breakout/Breakout'

function App() {
  return (
    <div className="App">
    {/* <CartPole />  <-- Comment this out */}
    {/*<MountainCar /> */ }
    {/*<FrozenLake />*/}
    {<Breakout/>}
    </div>
  );
}

export default App;
