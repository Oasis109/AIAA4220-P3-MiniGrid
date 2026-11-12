"""Check exact budgets, curriculum transition, and real DoorKey success semantics."""
import unittest
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from common import MinigridFeaturesExtractor, evaluate, load_config, make_env
from train import validate

class ProtocolTests(unittest.TestCase):
    def test_budget_validation(self):
        for path in ("configs/formal.json", "configs/smoke.json"):
            c=load_config(path)
            validate(c)
            c["total_steps"] += 1
            with self.assertRaises(ValueError):
                validate(c)
    def test_observation_and_transfer(self):
        for size in (5,6,8):
            env=make_env(f"MiniGrid-DoorKey-{size}x{size}-v0")
            try:
                a,_=env.reset(seed=100)
                b,_=env.reset(seed=100)
                self.assertEqual(a.shape,(3,7,7))
                np.testing.assert_array_equal(a,b)
                self.assertTrue(env.observation_space.contains(a))
            finally:
                env.close()
    def test_success_and_truncation(self):
        # Configure known reachable goal to check original reward semantics.
        env=make_env("MiniGrid-DoorKey-6x6-v0")
        try:
            env.reset(seed=0)
            goal=(env.unwrapped.width-2, env.unwrapped.height-2)
            env.unwrapped.agent_pos=np.array([goal[0]-1,goal[1]])
            env.unwrapped.agent_dir=0
            _,reward,terminated,truncated,_=env.step(2)
            self.assertGreater(reward,0)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            env.reset(seed=0)
            env.unwrapped.step_count=env.unwrapped.max_steps-1
            _,reward,_,truncated,_=env.step(0)
            self.assertTrue(truncated)
            self.assertEqual(reward,0)
        finally:
            env.close()

if __name__ == "__main__":
    unittest.main()
