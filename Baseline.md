Tema: Adversarial Robustness in Anomaly Detection Systems for Cyber Defence
Pergunta central: Como detectores de anomalia para tráfego, logs ou séries temporais se comportam sob ataques adversariais realistas, como noise injection, mimicry e evasão?
Hipótese: detectores com bom desempenho em ambiente “limpo” sofrem degradação relevante quando o atacante manipula a distribuição temporal, as features de fluxo ou o padrão estatístico do comportamento malicioso. Isso é especialmente importante em NIDS/IDS baseados em ML, onde ataques de evasão são um dos cenários mais estudados.

O ponto forte da sua ideia é que ela conecta três camadas ao mesmo tempo. Primeiro, cyber defence operacional, porque IDS/NIDS e detectores de anomalia são parte real de defesa de rede. Segundo, cyber warfare/adversarial tradecraft, porque o atacante deliberadamente adapta o comportamento para parecer benigno. Terceiro, robustez de IA, porque o problema deixa de ser só classificação e vira resistência a manipulação. O MITRE ATT&CK, por exemplo, é amplamente usado como base para modelar TTPs reais de adversários em defesa cibernética.

O que você propôs pode ser quebrado em três eixos de ataque:

1. Ataque adversarial clássico
Aqui o atacante perturba features de entrada para empurrar a amostra maliciosa para a região “normal” do espaço de decisão. Em IDS baseados em fluxo, isso costuma aparecer como pequenas alterações em estatísticas de tráfego, tempos entre pacotes, tamanhos, duração de sessão, contagem de flags, etc. Em séries temporais, a versão análoga é gerar adversarial examples temporais que preservem a funcionalidade do ataque, mas mudem o padrão aprendido pelo detector.

2. Noise injection
Aqui o objetivo não é necessariamente “parecer benigno” de forma precisa, mas degradar a sensibilidade do detector adicionando ruído, jitter temporal, eventos espúrios, pacotes de enchimento, bursts artificiais ou alterações leves na sequência observada. Em detectores de séries temporais, isso pode reduzir separabilidade entre normal e anômalo, aumentar falso negativo ou forçar aumento de falso positivo. A literatura de detecção de anomalias em séries temporais destaca justamente que esses modelos dependem fortemente de padrões temporais e estruturais, então perturbações aparentemente pequenas podem deslocar a decisão.

3. Mimicry / evasion realista
Esse é o mais interessante para cyber warfare. O atacante não só adiciona ruído: ele tenta imitar tráfego legítimo, ritmos humanos, padrões de beaconing mais naturais, distribuição de tamanhos ou cadência semelhante a aplicações normais. Em termos de segurança ofensiva/defensiva, isso é mais realista do que FGSM puro, porque muitos ataques de pesquisa assumem acesso e controle sobre features que, na prática, o adversário talvez não consiga manipular livremente. Existe inclusive trabalho recente argumentando que parte dos ataques adversariais publicados contra NIDS ainda tem lacuna de praticidade operacional no mundo real.

Então, a melhor versão da sua pergunta não é apenas:

“o que acontece com o detector sob ataque adversarial, noise injection e mimicry?”

Mas sim:

“Qual é a degradação de robustez de detectores de anomalia cibernéticos sob perturbações adversariais temporalmente plausíveis e operacionalmente realizáveis?”

Isso eleva bastante o nível.

Como eu estruturaria isso como problema de pesquisa
Opção A — foco acadêmico forte

Título: Robustness of Time-Series Anomaly Detectors Against Adversarial Evasion in Cyber Defence Scenarios

Questões:

Quanto a performance cai sob ataques adversariais em séries temporais?
Quais ataques são mais efetivos: perturbação mínima, noise injection ou mimicry?
Quais arquiteturas degradam menos: autoencoder, LSTM, Transformer, isolation-based, one-class methods?
Adversarial training ou data augmentation melhora robustez sem destruir recall em ambiente limpo?
Opção B — foco mais “cyber warfare real”

Título: Operational Evasion of ML-Based IDS Through Adversarial Traffic Shaping and Mimicry

Questões:

Um atacante consegue remodelar tráfego malicioso para cruzar o limiar de normalidade?
Quais features são mais exploráveis para evasão?
Detectores treinados em datasets públicos resistem a tráfego adaptativo mais realista?
Existe diferença entre ataque white-box, gray-box e black-box? O NIST trata formalmente essas distinções de conhecimento/capacidade do atacante.
Threat model que deixaria isso muito sólido

Você precisa especificar bem o adversário:

Objetivo: evasão, isto é, causar falso negativo.
Conhecimento: white-box, gray-box ou black-box.
Capacidade: pode alterar features diretamente, só o timing, só payload-independent metadata, ou apenas comportamento agregado?
Restrição operacional: o ataque precisa continuar funcional.
Restrição de plausibilidade: a perturbação não pode gerar tráfego absurdo ou impossível.

Sem isso, o trabalho fica parecendo benchmark de AML genérico. Com isso, vira trabalho de defesa cibernética sério. Essa taxonomia bate diretamente com a estrutura conceitual do NIST para AML.

Métricas que importam de verdade

Não fique só em accuracy.

Use:

TPR/Recall sob ataque
FNR sob ataque
AUC limpa vs. AUC atacada
Attack Success Rate
Perturbation cost
Stealth / plausibility
Transferability entre modelos
Robust accuracy ou equivalente operacional

Em cyber warfare, às vezes o dado mais importante é:
“quanto o atacante precisa distorcer o comportamento para evadir?”
Se ele precisa distorcer muito, a evasão é menos realista. Se precisa de pouco, você achou uma fragilidade séria.

O que torna sua ideia realmente boa

Ela evita um problema comum em trabalhos de detecção: mostrar número alto em dataset público e parar aí.
Seu foco passa a ser:

detector sob pressão,
adversário adaptativo,
ambiente contestado,
robustez em vez de performance estática.

Isso está muito mais próximo de uso defensivo real, especialmente em IDS/NIDS e monitoramento temporal. A literatura recente em NIDS adversarial e em detecção temporal reforça exatamente essa lacuna entre desempenho nominal e robustez real.

Minha avaliação direta

Sim, essa ideia entra bem mais fundo em cyber warfare real.
Na verdade, ela é melhor formulada como:

“resiliência do detector contra um adversário adaptativo”

e não apenas “detecção de anomalias”.

Se você quiser uma formulação forte para proposta, eu escreveria assim:

Proposta de pesquisa
Investigar a robustez adversarial de sistemas de detecção de anomalias aplicados à defesa cibernética, avaliando o impacto de ataques de evasão, noise injection e mimicry sobre detectores baseados em séries temporais e tráfego de rede, com foco em degradação operacional, plausibilidade do ataque e efetividade de contramedidas como adversarial training e robust feature engineering.

EPIC: Adversarial Robustness in Anomaly Detection Systems
🎯 Objetivo do EPIC

Construir uma plataforma experimental completa para:

avaliar, atacar e endurecer detectores de anomalia (IDS/NIDS / séries temporais) sob cenários realistas de evasão adversarial.

🧱 1. Arquitetura de Alto Nível
[Data Layer]
    ↓
[Feature Engineering Layer]
    ↓
[Detection Models]
    ↓
[Adversarial Attack Engine]
    ↓
[Evaluation & Metrics Engine]
    ↓
[Robustness Enhancement Layer]
    ↓
[Experiment Orchestrator]
🧩 2. Breakdown do EPIC (com histórias técnicas)
🔷 EPIC-1: Dataset & Data Pipeline
Objetivo

Criar base confiável para treino e simulação de ataques.

Tasks
1.1 Seleção de datasets
CICIDS2017 / CICIDS2018
UNSW-NB15
TON_IoT
Dataset temporal (ex: NAB ou logs reais)
1.2 Normalização
conversão para séries temporais
agregação por janela (windowing):
1s, 5s, 30s, 1min
1.3 Feature extraction
estatísticas de fluxo:
bytes, packets, duration
temporal:
inter-arrival time
burstiness
comportamental:
frequência por host
entropy de destinos
1.4 Labeling
normal vs attack
multi-class opcional (para análise mais rica)
🔷 EPIC-2: Detection Models (Baseline)
Objetivo

Criar múltiplos detectores com comportamentos distintos.

Modelos obrigatórios
2.1 Statistical / Classical
Isolation Forest
One-Class SVM
2.2 Deep Learning (temporal)
LSTM Autoencoder
GRU-based detector
Transformer encoder (time series)
2.3 Reconstruction-based
Autoencoder clássico
Variational Autoencoder
Output esperado

Cada modelo deve expor:

predict(x)
score(x)
threshold
🔷 EPIC-3: Threat Model Definition
ESSENCIAL — isso diferencia pesquisa séria

Baseado no que você já estruturou :

3.1 Objetivo do atacante
evasão → falso negativo
3.2 Conhecimento
White-box
Gray-box
Black-box
3.3 Capacidade

Definir constraints explícitas:

Tipo	Pode modificar
Feature-level	features diretamente
Temporal	timing / sequência
Network-realistic	apenas comportamento plausível
3.4 Constraints operacionais
ataque deve continuar funcional
sem valores impossíveis
sem padrões absurdos
🔷 EPIC-4: Adversarial Attack Engine
🔥 Core do sistema
4.1 Attack Class: Base Interface
class AdversarialAttack:
    def generate(self, x, model):
        pass
4.2 Ataques a implementar
⚔️ A. Feature-space adversarial attack
FGSM adaptado
PGD para séries temporais
constrained optimization

Constraints:

bounded perturbation (ε)
preserving semantics
⚔️ B. Noise Injection

Simulações:

jitter temporal
packet padding
random bursts
Gaussian noise controlado
x_adv = x + noise(t)
⚔️ C. Mimicry Attack (mais importante)

Simular comportamento legítimo:

modelar distribuição normal:
KDE / Gaussian Mixture
otimizar:
minimize distance_to_normal_distribution
subject to attack_functionality

Exemplos:

suavizar periodicidade
simular comportamento humano
reduzir spikes
⚔️ D. Black-box attack
query-based attack
evolutionary strategies
Bayesian optimization
🔷 EPIC-5: Evaluation Framework
Métricas obrigatórias (do seu próprio texto )
5.1 Performance limpa
Accuracy
Precision / Recall
AUC
5.2 Sob ataque
Attack Success Rate (ASR)
Δ Recall
Δ AUC
5.3 Robustness metrics
Robust Accuracy
Perturbation magnitude (||δ||)
Stealth score
5.4 Métrica CRÍTICA

custo de evasão

cost = ||perturbation|| + deviation_from_plausibility
🔷 EPIC-6: Robustness Enhancement
Objetivo

Transformar análise em defesa real

6.1 Adversarial Training
incluir samples adversariais no treino
curriculum learning
6.2 Feature hardening
remover features manipuláveis
agregar features robustas
6.3 Temporal smoothing
reduzir sensibilidade a jitter
6.4 Ensemble methods
combinar múltiplos detectores
🔷 EPIC-7: Experiment Orchestration
7.1 Runner
run_experiment(
    model,
    dataset,
    attack,
    threat_model
)
7.2 Logging
MLflow / Weights & Biases
tracking de:
seed
config
métricas
7.3 Reprodutibilidade
config YAML
versionamento de dataset
🔷 EPIC-8: Analysis Layer
Objetivo

Transformar números em insight de cyber warfare

8.1 Comparações
modelo vs modelo
ataque vs ataque
white vs black-box
8.2 Perguntas-chave
qual ataque quebra mais fácil?
qual modelo é mais resiliente?
quanto custa evadir?
8.3 Output
tabelas
gráficos:
ROC sob ataque
curva custo vs evasão
🧪 3. Definition of Done (DoD)

O EPIC só está completo se:

✔️ Pelo menos 3 modelos implementados
✔️ 3 tipos de ataque funcionando
✔️ threat model formalizado
✔️ pipeline reprodutível
✔️ métricas sob ataque computadas
✔️ análise comparativa feita

⚠️ 4. Riscos técnicos reais
ataques irreais (muito comuns na literatura)
datasets não representativos
overfitting em ambiente limpo
métricas enganadoras
🚀 5. Extensões futuras (nível pesquisa forte)
Online learning adversarial
Concept drift + adversarial
Reinforcement learning attacker
Simulação de APT (baseado em MITRE ATT&CK)
🧠 TL;DR técnico

Você não está construindo só um detector.

Você está construindo um campo de batalha experimental onde:

o detector tenta classificar
o atacante tenta enganar
você mede quem vence — e a que custo