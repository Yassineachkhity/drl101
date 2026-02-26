import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor



def PPOmodel(env):
    
    model = PPO(policy= "MlpPolicy",
                env = env,
                n_steps = 1024,
                batch_size = 64,
                n_epochs = 8,
                gamma = 0.999,
                gae_lambda = 0.98,
                ent_coef = 0.01,
                verbose=1)
    model.learn(total_timesteps=10000000)

    model_name = "ppo-LunarLander-v3"

    eval_env = Monitor(gym.make('LunarLander-v3'))

    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)

    print(f"mean_reward={mean_reward:.2f} +/- {std_reward}")


def main():

    
    env = gym.make("LunarLander-v3")
    observation, info = env.reset()
    PPOmodel(env)
    action_shape = env.action_space.n
    observation_shape = env.observation_space.shape
    action_samples = env.action_space.sample()
    observation_samples = env.observation_space.sample()



    for _ in range(10):
        action = env.action_space.sample()
        print("Action: ", action)
        observation,reward, terminated, truncated, info = env.step(action)
                        
        print(f"observation: {observation}")
                            
        print("reward: ", reward)

        print("=" * 15)

        if terminated or truncated:
                 observation, info =  env.reset()

    print("metadata: actionShape = ", action_shape, "ObservationShape = ", observation_shape)

    env.close()


if __name__ == "__main__":
        main()

















