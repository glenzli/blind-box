# 资料与思想来源

条目说明正文借用了哪项论证、观察或方法，以及这个来源支持的范围。对语言形式与意义的争论，可以并读 Bender 与 Koller、Piantadosi 与 Hill。关于模型结构、生成、概率和解释实验的一手文献，另见[全书来源导航](../SOURCES.md)。

## 身份、第一人称与叙事

<a id="locke-1694"></a><a id="user-content-locke-1694"></a>
- John Locke, *An Essay Concerning Human Understanding*, Book II, Chapter XXVII, 2nd ed., 1694, [Project Gutenberg text](https://www.gutenberg.org/ebooks/10615)。用途：意识连续性与人格同一性问题的经典起点。边界：Locke 讨论的是 person，不是软件版本规范；第 1 章只借用问题结构，不把 checkpoint 类比为人的灵魂或身体。

<a id="parfit-1984"></a><a id="user-content-parfit-1984"></a>
- Derek Parfit, [*Reasons and Persons*](https://doi.org/10.1093/019824908X.001.0001), Oxford University Press, 1984。用途：同一性与心理连续性可以分离、连续性可以分支的论证背景。边界：分支思想实验不能直接决定复制模型的道德地位。

<a id="ricoeur-1992"></a><a id="user-content-ricoeur-1992"></a>
- Paul Ricoeur, [*Oneself as Another*](https://doi.org/10.7208/chicago/9780226844541.001.0001), University of Chicago Press, 1992, 第五、六研究。用途：区分数值同一性、随时间延续的自我与叙事身份。边界：叙事的连贯性支持对连续性的描述，是否存在相应的持续主体还需其他根据。

<a id="perry-1979"></a><a id="user-content-perry-1979"></a>
- John Perry, [“The Problem of the Essential Indexical”](https://doi.org/10.2307/2025959), *Noûs* 13(1), 1979。用途：第一人称和其他 indexical 的行动相关功能。边界：能够正确使用“我”不充分推出说话者具有人类式自我知识。

<a id="benveniste-1971"></a><a id="user-content-benveniste-1971"></a>
- Émile Benveniste, “Subjectivity in Language,” in *Problems in General Linguistics*, University of Miami Press, 1971（法文原文 1958）。用途：主体位置如何在话语中由“我/你”关系建立。边界：语言中的主体位置与形而上主体不是同一个断言。

<a id="austin-1962"></a><a id="user-content-austin-1962"></a>
- J. L. Austin, [*How to Do Things with Words*](https://doi.org/10.1093/acprof:oso/9780198245537.001.0001), Oxford University Press，初版 1962，链接为 1975 年第二版。用途：区分句子内容与承诺、命令、道歉等言语行为的成立条件。边界：承诺是否生效还要看说话者的身份、程序和制度位置。

<a id="goffman-1981"></a><a id="user-content-goffman-1981"></a>
- Erving Goffman, [*Forms of Talk*](https://www.pennpress.org/9780812211122/forms-of-talk/), University of Pennsylvania Press, 1981。用途：用 animator、author、principal 及 footing 拆分“说话者”。边界：第 4 章把它作为分析类比，不声称模型系统与广播、演讲等原始案例完全同构。

<a id="shanahan-2023"></a><a id="user-content-shanahan-2023"></a>
- Murray Shanahan, Kyle McDonell, and Laria Reynolds, [“Role Play with Large Language Models”](https://doi.org/10.1038/s41586-023-06647-8), *Nature* 623, 2023。用途：把对话模型的第一人称、自我描述和表面意图分析为角色扮演。边界：role-play 是一种有解释力的高层描述，不是模型所有行为的完备机制理论。

## 训练语料、作者性与来源

<a id="bakhtin-1986"></a><a id="user-content-bakhtin-1986"></a>
- Mikhail Bakhtin, *Speech Genres and Other Late Essays*, University of Texas Press, 1986。用途：任何话语都处在既有体裁与他人话语的历史中。边界：人类话语的复调性不能抹平训练数据收集、复制和规模化处理的特殊问题。

<a id="foucault-1969"></a><a id="user-content-foucault-1969"></a>
- Michel Foucault, “What Is an Author?”, 1969；英文收入 *Language, Counter-Memory, Practice*, Cornell University Press, 1977。用途：作者不只是文本的生物来源，也是组织、归类和分配话语责任的制度功能。边界：这不是现行版权法结论。

<a id="bender-2021"></a><a id="user-content-bender-2021"></a>
- Emily M. Bender, Timnit Gebru, Angelina McMillan-Major, and Shmargaret Shmitchell, [“On the Dangers of Stochastic Parrots: Can Language Models Be Too Big?”](https://doi.org/10.1145/3442188.3445922), FAccT 2021。用途：“随机鹦鹉”隐喻的原始论证语境，以及规模、语料、环境与社会风险之间的联系。边界：隐喻不等于逐字回放模型，也不是对泛化机制的完整技术描述。

<a id="gebru-2021"></a><a id="user-content-gebru-2021"></a>
- Timnit Gebru et al., [“Datasheets for Datasets”](https://doi.org/10.1145/3458723), *Communications of the ACM* 64(12), 2021。用途：把数据来源、采集、组成、用途和维护责任变成可记录对象。边界：datasheet 改善可见性，不能独自解决许可、公平或作者归属。

<a id="carlini-2021"></a><a id="user-content-carlini-2021"></a>
- Nicholas Carlini et al., [“Extracting Training Data from Large Language Models”](https://www.usenix.org/conference/usenixsecurity21/presentation/carlini-extracting), USENIX Security 2021。用途：在 GPT-2 实验中识别出逐字复现的训练文本。边界：这一观察说明指定模型在所测条件下可能重现原文，其他模型和提示的复现频率需要实测。

<a id="mitchell-2019"></a><a id="user-content-mitchell-2019"></a>
- Margaret Mitchell et al., [“Model Cards for Model Reporting”](https://doi.org/10.1145/3287560.3287596), FAccT 2019。用途：模型用途、评测、限制和版本应伴随工件披露。边界：model card 是报告机制，不是完整责任分配制度。

## 对话、共同生产与分布式行动

<a id="clark-1996"></a><a id="user-content-clark-1996"></a>
- Herbert H. Clark, [*Using Language*](https://doi.org/10.1017/CBO9780511620539), Cambridge University Press, 1996。用途：语言使用是一种参与者协调的共同活动。边界：共同活动的框架不要求把所有参与部件视为同等主体。

<a id="suchman-1987"></a><a id="user-content-suchman-1987"></a>
- Lucy A. Suchman, [*Plans and Situated Actions: The Problem of Human-Machine Communication*](https://books.google.com/books?id=AJ_eBJtHxmsC), Cambridge University Press, 1987。用途：行动如何在具体情境中形成，计划如何成为行动资源而非完备脚本。边界：对早期交互系统的分析需要重新解释后才能用于现代模型。

<a id="hutchins-1995"></a><a id="user-content-hutchins-1995"></a>
- Edwin Hutchins, [*Cognition in the Wild*](https://mitpress.mit.edu/9780262581462/cognition-in-the-wild/), MIT Press, 1995。用途：认知任务可以分布于人、工件和表征之间。边界：分布式认知不自动把每个组件变成道德主体，也不取消组织责任。

<a id="clark-chalmers-1998"></a><a id="user-content-clark-chalmers-1998"></a>
- Andy Clark and David Chalmers, [“The Extended Mind”](https://doi.org/10.1093/analys/58.1.7), *Analysis* 58(1), 1998。用途：稳定耦合的外部资源在何种条件下可以被视为认知过程的一部分。边界：工具被调用一次，不足以满足稳定可用、自动信赖等强耦合条件。

<a id="weizenbaum-1966"></a><a id="user-content-weizenbaum-1966"></a>
- Joseph Weizenbaum, [“ELIZA—A Computer Program for the Study of Natural Language Communication between Man and Machine”](https://doi.org/10.1145/365153.365168), *Communications of the ACM* 9(1), 1966。用途：查阅 ELIZA 的实现和作者报告的对话观察。边界：对话示例与观察提供历史个案，当代产品中的用户归因需要另外测量。

<a id="nass-moon-2000"></a><a id="user-content-nass-moon-2000"></a>
- Clifford Nass and Youngme Moon, [“Machines and Mindlessness: Social Responses to Computers”](https://doi.org/10.1111/0022-4537.00153), *Journal of Social Issues* 56(1), 2000。用途：用户会把礼貌、互惠、人格等社会规则施加于计算机。边界：这些实验说明社会反应，不证明用户相信机器具有意识。

<a id="luger-sellen-2016"></a><a id="user-content-luger-sellen-2016"></a>
- Ewa Luger and Abigail Sellen, [“Like Having a Really Bad PA: The Gulf between User Expectation and Experience of Conversational Agents”](https://doi.org/10.1145/2858036.2858288), CHI 2016。用途：对话界面会制造能力预期，而系统反馈不足会扩大预期与实际能力的鸿沟。边界：研究对象早于当代大模型，结论用于设计问题而非性能外推。

## 解释、忠实性与事后叙事

<a id="dennett-1987"></a><a id="user-content-dennett-1987"></a>
- Daniel C. Dennett, [*The Intentional Stance*](https://mitpress.mit.edu/9780262540537/the-intentional-stance/), MIT Press, 1987。用途：信念、欲望和理性语言可以作为预测复杂系统的立场。边界：预测有用不等于相关心理状态已被还原或现象体验已被证明。

<a id="lipton-2018"></a><a id="user-content-lipton-2018"></a>
- Zachary C. Lipton, [“The Mythos of Model Interpretability”](https://doi.org/10.1145/3233231), *Queue* 16(3), 2018。用途：区分透明性、事后解释以及可解释性的不同目的。边界：分类框架不替代特定方法的实验评估。

<a id="miller-2019"></a><a id="user-content-miller-2019"></a>
- Tim Miller, [“Explanation in Artificial Intelligence: Insights from the Social Sciences”](https://doi.org/10.1016/j.artint.2018.07.007), *Artificial Intelligence* 267, 2019。用途：解释具有对比性、选择性和社会互动性质。边界：符合人类解释偏好不保证解释忠实于模型机制。

<a id="jacovi-goldberg-2020"></a><a id="user-content-jacovi-goldberg-2020"></a>
- Alon Jacovi and Yoav Goldberg, [“Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?”](https://aclanthology.org/2020.acl-main.386/), ACL 2020。用途：区分解释的说服力与对实际计算的忠实性。边界：评估某种解释时仍需说明所用测试与证据范围。

<a id="rudin-2019"></a><a id="user-content-rudin-2019"></a>
- Cynthia Rudin, [“Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead”](https://doi.org/10.1038/s42256-019-0048-x), *Nature Machine Intelligence* 1, 2019。用途：在高风险场景中质疑用事后解释替代本身可审查的决策模型。边界：论证针对适用的高风险预测任务，不能直接推出大型生成模型在所有用途上都应被简单模型替换。

## 意义、理解与经验

<a id="turing-1950"></a><a id="user-content-turing-1950"></a>
- Alan M. Turing, [“Computing Machinery and Intelligence”](https://doi.org/10.1093/mind/LIX.236.433), *Mind* 59(236), 1950。用途：以可操作的模仿游戏重构“机器能思考吗”的提问。边界：行为测试是方法论提案，不是对意识、意义或道德地位的充分判据。

<a id="wittgenstein-1953"></a><a id="user-content-wittgenstein-1953"></a>
- Ludwig Wittgenstein, *Philosophical Investigations*, 1953。用途：意义与使用、规则和语言游戏之间的联系。边界：意义即使用的阅读并不自动判定模型是否参与了与人相同的生活形式。

<a id="searle-1980"></a><a id="user-content-searle-1980"></a>
- John R. Searle, [“Minds, Brains, and Programs”](https://doi.org/10.1017/S0140525X00005756), *Behavioral and Brain Sciences* 3(3), 1980。用途：语法操作是否足以产生语义的经典反对论证。边界：中文房思想实验有大量争议，也不是针对神经语言模型的经验研究。

<a id="harnad-1990"></a><a id="user-content-harnad-1990"></a>
- Stevan Harnad, [“The Symbol Grounding Problem”](https://doi.org/10.1016/0167-2789(90)90087-6), *Physica D* 42, 1990。用途：符号怎样通过非符号能力连接对象与范畴的问题。边界：它提出问题与架构方向，不规定唯一 grounding 路径。

<a id="brandom-1994"></a><a id="user-content-brandom-1994"></a>
- Robert B. Brandom, *Making It Explicit*, Harvard University Press, 1994。用途：把概念内容联系到给出理由、承担承诺和接受纠正的规范实践。边界：能生成理由形式不等于已经获得社会承认的承诺资格。

<a id="bender-koller-2020"></a><a id="user-content-bender-koller-2020"></a>
- Emily M. Bender and Alexander Koller, [“Climbing towards NLU: On Meaning, Form, and Understanding in the Age of Data”](https://aclanthology.org/2020.acl-main.463/), ACL 2020。用途：严格区分语言形式与交际意义，反对由形式任务直接推断 human-analogous NLU。边界：论证针对仅从形式训练的系统；多模态、工具和社会互动需要另行分析。

<a id="piantadosi-hill-2022"></a><a id="user-content-piantadosi-hill-2022"></a>
- Steven T. Piantadosi and Felix Hill, [“Meaning without Reference in Large Language Models”](https://arxiv.org/abs/2208.02957), 2022。用途：从概念角色语义学出发，论证模型内部关系可能承载某些意义。边界：这是对“完全无意义”论断的反驳，不证明指称 grounding、主观经验或人类式理解已经具备。

<a id="nagel-1974"></a><a id="user-content-nagel-1974"></a>
- Thomas Nagel, [“What Is It Like to Be a Bat?”](https://doi.org/10.2307/2183914), *The Philosophical Review* 83(4), 1974。用途：标出主观经验问题不能被第三人称功能描述无余替代的立场。边界：该论证既不能从模型行为推出经验，也不能从我们缺乏访问手段推出模型必无经验。

## 真值、错误与认识论可靠性

<a id="lin-2022"></a><a id="user-content-lin-2022"></a>
- Stephanie Lin, Jacob Hilton, and Owain Evans, [“TruthfulQA: Measuring How Models Mimic Human Falsehoods”](https://aclanthology.org/2022.acl-long.229/), ACL 2022。用途：在刻意涵盖常见人类误解的问题上，对照多个模型回答的真实性。边界：结果受问题设计、模型家族、提示与评分协议限制。

<a id="kadavath-2022"></a><a id="user-content-kadavath-2022"></a>
- Saurav Kadavath et al., [“Language Models (Mostly) Know What They Know”](https://arxiv.org/abs/2207.05221), 2022。用途：在特定格式与任务上研究模型对答案正确性的自评和校准。边界：“P(True)”等行为能力不是不可错的内省通道，在新任务上也可能失准。

<a id="kalai-vempala-2023"></a><a id="user-content-kalai-vempala-2023"></a>
- Adam Tauman Kalai and Santosh S. Vempala, [“Calibrated Language Models Must Hallucinate”](https://doi.org/10.1145/3618260.3649777), STOC 2024，另有 [2023 年预印本](https://arxiv.org/abs/2311.14648)。用途：在指定生成校准与事实频率条件下，分析不可由训练材料判定的任意事实的错误率。边界：引用定理时需保留其事实类型、校准和最大事实概率条件。

<a id="frankfurt-2005"></a><a id="user-content-frankfurt-2005"></a>
- Harry G. Frankfurt, *On Bullshit*, Princeton University Press, 2005（原论文 1986）。用途：区分“真假判断失败”与“对真值约束漠不关心”的信息行为。边界：该概念原本包含说话者态度；用于模型时，本卷只借它分析系统输出与证据的关系，不归属未经证明的意图。

## 对齐、人格、代理与责任

<a id="gabriel-2020"></a><a id="user-content-gabriel-2020"></a>
- Iason Gabriel, [“Artificial Intelligence, Values, and Alignment”](https://doi.org/10.1007/s11023-020-09539-2), *Minds and Machines* 30, 2020。用途：把“对齐谁、按何种价值、如何处理分歧”置于技术目标之前。边界：规范分类不能单独给出训练算法或合法政策。

<a id="ouyang-2022"></a><a id="user-content-ouyang-2022"></a>
- Long Ouyang et al., [“Training Language Models to Follow Instructions with Human Feedback”](https://papers.nips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract-Conference.html), NeurIPS 2022。用途：说明示范、偏好模型和策略优化怎样改变助手可见行为。边界：研究表明的是按指定标注者、协议与评估任务测得的行为差异。

<a id="bai-2022"></a><a id="user-content-bai-2022"></a>
- Yuntao Bai et al., [“Constitutional AI: Harmlessness from AI Feedback”](https://arxiv.org/abs/2212.08073), 2022。用途：说明规则文本、模型反馈和偏好训练如何参与行为约束。边界：constitution 是训练与审查方案中的原则集合，不等同于政治意义上的完整宪制或价值共识。

<a id="sharma-2023"></a><a id="user-content-sharma-2023"></a>
- Mrinank Sharma et al., [“Towards Understanding Sycophancy in Language Models”](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0105f7972202c1d4fb817da9f21a9663-Abstract-Conference.html), ICLR 2024，另有 [2023 年预印本](https://arxiv.org/abs/2310.13548)。用途：提供偏好反馈可能奖励迎合用户信念的经验案例。边界：结果针对所测模型、任务和偏好数据。

<a id="matthias-2004"></a><a id="user-content-matthias-2004"></a>
- Andreas Matthias, [“The Responsibility Gap: Ascribing Responsibility for the Actions of Learning Automata”](https://doi.org/10.1007/s10676-004-3422-1), *Ethics and Information Technology* 6, 2004。用途：学习系统行为不易被操作者预见时，传统归责条件受到怎样的压力。边界：存在可预见性困难不等于无人负责，也不自动赋予机器责任主体地位。

<a id="elish-2019"></a><a id="user-content-elish-2019"></a>
- Madeleine Clare Elish, [“Moral Crumple Zones: Cautionary Tales in Human-Robot Interaction”](https://doi.org/10.17351/ESTS2019.260), *Engaging Science, Technology, and Society* 5, 2019。用途：警惕把复杂自动化系统的失败集中归咎于控制能力有限的最近人类操作者。边界：避免替罪羊不等于免除操作者的一切责任；应回到实际控制与制度设计。

<a id="raji-2020"></a><a id="user-content-raji-2020"></a>
- Inioluwa Deborah Raji et al., [“Closing the AI Accountability Gap”](https://doi.org/10.1145/3351095.3372873), FAccT 2020。用途：把审计、文档、组织流程和产品生命周期纳入责任结构。边界：内部审计框架不是法律责任的最终分配，也不能代替外部监督。
