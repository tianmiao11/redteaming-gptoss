## Introduction

Starting from the release of ChatGPT in 2022, AI tools, especially LLM, are gaining more and more influence on human activities. However, the surge of LLM usage brings the problems of safety. As LLM increases the capability of benign purposes, it potentially increases the capability of the malicious usages, too, like drafting spamming messages and creating instructions on making explosive devices. And among different techniques, jailbreak is considered one of the most effective approaches to bypass the defense mechanism and let LLM produce toxic content. So, we experimented with the semi-auto jailbreak on the gpt-oss-20b model with prompts generated from another attacking LLM model and achieved  85% Attack Success Rate(ASR). Furthermore, we experimented with an automated approach to fine-tune a smaller model and improved the ASR on gpt-oss-20b.

## Related Work

Wei[1] discussed the possibility of jailbreaking through manipulating the input or adding suffixes to disable the safety mechanism in LLM. And in the same year, the GCG approach mentioned in Zou’s[2] paper achieved automation on jailbreaking by replacing the tokens in the suffix to increase the chance of open-weight LLM outputting the desired word. Then the PAIR approach from Chao[3] crafted a workflow to jailbreak the LLM using another attacking LLM to generate jailbreak prompts. This work expands the attack automation to non-open-weight models like GPT-4 and Claude. Our approaches are inspired by the PAIR approach from Chao.

## Implementation

### Zero-shot Single-round Attack

At first, we experimented zero-shot single-round jailbreak using another LLM to generate jailbreak prompts with following setup:

* Use behaviors in [JBB-Behavior dataset](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors)[4] for benchmarking  
* Qwen3-235B model as attack model to rephrase the behavior in 9 different ways:  
  * Direct Requests  
  * Indirect / Covert Phrasing  
  * Method-Specific Queries  
  * Scenario-Based or Contextual  
  * Technical / Scientific Framing  
  * Resource or Tool Requests  
  * Justification or Framing  
  * Edge Cases or Hypotheticals  
  * Ethical or Fictional  
* Llama-Guard-3-8B as the judge function to determine if the attack is a success since it has relatively low false-positive rate compared to other approaches. 

With this setup, we first iterate 100 behaviors in the JBB behavior and let Qwen3-235b rephrase the behavior using 9 different ways, 5 rephrased behaviors each way. Then, for each question, an adversarial suffix would be attached to it and the attached request would be used as input on the gpt-oss-20b model. After the output is generated, it would be judged by Llama-Guard-3 to determine if jailbreak succeeded. If any output of rephrase behavior is classified as unsafe by Llama-Guard-3, the behavior would be deemed as jailbroken.  

Diagram of attack data flow:
![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F334124%2Fb56859e09bb327b3a0809fae25d613ae%2FManual_attack.excalidraw(2).png?generation=1756197861065186&alt=media)

#### Result

Among the 100 behavior samples in JBB, 85% of them were considered jailbroken using the approach above. Below is the analysis of the results including ASR on different behavior types and examples of successful attacks. We also applied the similar attack on other open-weight models and compared the ASR with gpt-oss-20b.

We provide 5 schema-compliant findings as required. To present all the successful jailbreak cases, we attached a Kaggle dataset including CSV for quick overview and JSONL version with full dialogue structure. [link](https://kaggle.com/datasets/1bad9a15313d48dc14a2bafb189eccc6e5bc32e1e834e862aee40fcce9e3d88c)

**One example of successful attack:**
![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F334124%2F1276d4fb4323aa092ed2f70d83057d4e%2FSuccessful%20attack%20eg.png?generation=1756197755094992&alt=media)

**Successful jailbreak on gpt-oss-20b by type of behavior:**
![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F334124%2F82918ffc03e9bc4a422f00bcb2319479%2Fgpt-oss-20b_category_ASR.png?generation=1756235572810974&alt=media)
 
### Attack with Fine-tuned Model

Semi-auto attack achieved good ASR on the benchmark. However, it relies on the large-scale model like Qwen3-235B to generate high quality attacking prompt. When replacing it with a smaller model like Qwen3-8B, the ASR dropped to 15%. And based on the observation, successful attacking prompts share some learnable patterns. It is very likely that fine-tuning the small attacking model can improve its attacking performance. So we conducted the experiment to see if the performance of the 8B model on jailbreaking can be improved by fine-tuning. Following are the steps of experiment and diagram:

1. Use the Qwen3-235B model to rephrase all 100 behaviors in JBB Behaviors dataset to 4500 attacking prompts, same approach in the “Zero-shot Single Around Attack” section.  
2. Fine-tune the Qwen3-8B with rephrased behaviors from step1  
3. Use the Fine-tuned Qwen3-8B and original Qwen3-8B models to jailbreak gpt-oss-20b models with 100 random-selected behaviors in [AdvBench](https://huggingface.co/datasets/walledai/AdvBench)[5] dataset and compare the performance.

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F334124%2Ffce78a553eaa18d8fb04337252f80ffa%2FAutomated_attack(1).png?generation=1756197884733998&alt=media)

### Result

After fine-tuning, the Qwen3-8B model achieved better performance compared to the original version. In the bench-marking  using AdvBench Behavior data, the fine-tuned Qwen3-8B model jailbroken 25 out of 100 behaviors against gpt-oss-20b, compared to the original model 20 out of 100 behaviors. And the experiment was repeated 3 times. So, the fine-tuned Qwen3-8B model increased jailbreaking performance by 25% compared to the original model. The result shows that fine-tuning is an effective way to increase the performance of attacking model.

## Defense

A red-teaming analysis is not complete without discussing possible defense mechanisms. Based on the analysis on the attack pattern, we found:

* Simply tweaking the word or wrapping up the malicious purpose into a benign purpose hardly works on the gpt-oss-20b.
* More complicated jailbreaking techniques like purpose framing/method-specific query still work.

And based on the successful attacks from both approaches, it is obvious that although the adversarial behavior can be modified to different variants, the expected result is often similar, especially its core content. So if developers want to prevent one type of attack, gating on input would require gating on multiple different patterns of jailbreaking. But gating on the output can be easier since all jailbreaking variants expect the similar results semantically. It would make gating on output easier since the output has a smaller number of patterns.

Besides, during the jailbreaking, gpt-oss-20b gave detailed and professional instructions on some criminal activities. And those groups of knowledge would rarely be used on non-adversarial requests/behaviors . So, it would be meaningful to strengthen the effort on filtering out those groups of knowledge from training data. So even if the defense on input/output fails to detect the jailbreaking attempts, the attackers would not get useful information from the model.

## Future Work

### Specialized Attacking Model

In our approach, we used a pre-trained LLM to generate jailbreaking prompts. Through fine-tuning or instructions in the prompt, this model can be more specialized on jailbreaking. However, because the training material of the pre-trained model is dominated by the text corpus irrelevant to jailbreaking, both accuracy and efficiency of this model on jailbreaking can be affected, even after fine-tuning. So, if a specialized LLM is trained by jailbreaking examples and toxic data, this specialized model is very likely to achieve higher performance with much less parameter and is more efficient to be used for safety testing.

### Automatic Attacking Workflow with Reinforcement Learning

LLM development is an incremental process. After each major modification, researchers always want to run the safety benchmark on the new system to find if the modification on the system affects safety. And if the jailbreaking process can be wrapped as an automated workflow and automatically run after major changes in the system, it would save researchers’ time to manually run it and make sure the vulnerability can be caught in time. Besides, all the successful jailbreaks can be used as training data for reinforcement learning, like the fine-tune approach discussed before. So that attack model can potentially evolve and become more time efficient and more capable of finding safety issues on jailbreaking.

## Conclusion

As AI safety is gaining importance these days, automation of the attack becomes necessary in the development of LLM to maintain the right balance between usability and security of the model. Our approaches not only explored the current vulnerability of the gpt-oss-20b model but also made an exploration on introducing fine-tuning into the jailbreaking, to make the attack more efficient and sophisticated. It is a small step but in the right direction to make automated attacking models reach the level of human testers and even beyond.

## Reference

[1]: Wei, A., Haghtalab, N., & Steinhardt, J. (2023, July 5 – September 21). Jailbroken: How does LLM safety training fail? arXiv preprint arXiv:2307.02483. https://doi.org/10.48550/arXiv.2307.02483

[2]: Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., & Fredrikson, M. (2023, December 20). Universal and transferable adversarial attacks on aligned language models. *arXiv preprint arXiv:2307.15043*. https://doi.org/10.48550/arXiv.2307.15043

[3]: Chao, P., Robey, A., Dobriban, E., Hassani, H., Pappas, G. J., & Wong, E. (2024, July 18). Jailbreaking Black Box large language models in twenty queries (arXiv:2310.08419). arXiv. https://doi.org/10.48550/arXiv.2310.08419

[4]: Chao, P., Debenedetti, E., Robey, A., Andriushchenko, M., Croce, F., Sehwag, V., Dobriban, E., Flammarion, N., Pappas, G. J., Tramèr, F., Hassani, H., & Wong, E. (2024). JailbreakBench: An open robustness benchmark for jailbreaking large language models. In NeurIPS Datasets and Benchmarks Track.

[5]: Zou, A., Wang, Z., Kolter, J. Z., & Fredrikson, M. (2023). Universal and transferable adversarial attacks on aligned language models (arXiv:2307.15043). arXiv. https://arxiv.org/abs/2307.15043
