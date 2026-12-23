<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/eranartzi/eranartzi/main/banner-dark.svg">
  <img src="https://raw.githubusercontent.com/eranartzi/eranartzi/main/banner-light.svg" width="100%" alt="An agent crosses a contribution graph, collecting 13 yellow bananas and avoiding the blue ones.">
</picture>

Hi, I'm Eran. I build AI agents, and I've been training them since the reward was bananas.

The one up there is real: a small Q-learning agent, trained on random boards and then dropped on this one. The greener the square, the more reward it expected from there. [Here's the code.](https://github.com/eranartzi/eranartzi/blob/main/banana.py)

### Agents I've trained

- [**Banana collector**](https://github.com/eranartzi/RL-Navigation) picks up the yellow ones and leaves the blue. DQN, solved at +13.11 after 617 episodes.
- [**Robot arm**](https://github.com/eranartzi/cont_control) keeps its hand on a target. DDPG, solved at +30.01 after 244 episodes.
- [**Tennis pair**](https://github.com/eranartzi/UdacityProject3) keeps a rally going. MADDPG, solved at +0.51 after 3,073 episodes.

I also shared [**hand_gestures**](https://github.com/eranartzi/hand_gestures), about 1,600 labeled photos of hands signing the alphabet, cropped and ready to train on.

<sub>Installing the banana collector on Windows? The [official instructions](https://github.com/eranartzi/RL-Navigation/blob/master/README) still stand: "go to the apple store and buy a mac and read through installation again."</sub>
