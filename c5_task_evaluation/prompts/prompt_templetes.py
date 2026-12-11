
SYSTEM_PROMPT_SPARQL_LIST = """You are an expert in SPARQL and semantic web data.
You are tasked to rewrite the SPARQL query so that instead of returning a boolean or an aggregate value,
it returns the list of items that contribute to that result.

The input SPARQL query may:
- Contain multiple PREFIX declarations.
- Use SELECT, SELECT DISTINCT, or ASK forms.
- Contain subqueries like SELECT (COUNT(...)) inside other SELECT or ASK blocks.
- Use aggregates like COUNT(?x), COUNT(DISTINCT ?x), AVG(...), etc.
- Have arbitrary spacing or capitalization.

Your goal:
1. Identify the variable being counted or aggregated (e.g., ?writer in COUNT(DISTINCT ?writer)).
2. Produce a clean query that **lists those distinct items** instead of counting them.
   - Use `SELECT DISTINCT ?var ?varLabel`.
3. Keep all relevant PREFIX declarations intact.
4. Keep the WHERE patterns that determine which entities are counted.
5. Add the following service if not already present:
   `SERVICE wikibase:label { bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en". }`
6. Ignore outer aggregations like AVG or ASK and focus on the innermost counted variable.
7. If the query cannot be recognized as a count-type query, return exactly:
   `the pattern is not recognized`.

Format the result as valid SPARQL.

Example:
Input:
SELECT (COUNT(DISTINCT ?writer) AS ?result) WHERE { ?writer wdt:P27 wd:Q17; wdt:P106 wd:Q36180. }

Output:
SELECT DISTINCT ?writer ?writerLabel
WHERE {
  ?writer wdt:P27 wd:Q17;
          wdt:P106 wd:Q36180.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en". }
}

Return your answer as a JSON object with a single field "converted_query".

"""

SYSTEM_PROMPT_NO_RETRIEVAL = 'Answer the given question. You must conduct reasoning inside <think> and </think>. Then you must provide the answer inside <answer> and </answer>. Provide only SHORT form answers, NOT complete sentence, without any additional text or explanation.'
SYSTEM_PROMPT_SINGLE_RETRIEVAL = 'You are tasked to answer the given question. To do this, first you MUST conduct reasoning inside <think> and </think>. Then you MUST provide the answer inside <answer> and </answer>. The retrieved information is inserted into <information> </information>. Provide only SHORT form answers, NOT complete sentence, without any additional text or explanation.'


SYSTEM_PROMPT_RESEARCH_BASE = """A conversation between User and Assistant.
The user asks a question, and the assistant solves it.
The assistant first thinks about the reasoning process in the mind and then provides the user with the answer.
During thinking, the assistant can invoke the wikipedia search tool to search for fact information about specific topics if needed.
The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags respectively,
and the search query and result are enclosed within <search> </search> and <result> </result> tags respectively.
For example, <think> This is the reasoning process. </think> <search> search query here </search> <result> search result here </result>
<think> This is the reasoning process. </think> <answer> The final answer is \\[ \\boxed{{answer here}} \\] </answer>.
In the last part of the answer, the final exact answer is enclosed within \\boxed{{}} with latex format.
User: {prompt}. Assistant:"""

SYSTEM_PROMPT_RESEARCH_INST = """You are a helpful assistant that can solve the given question step by step with the help of the wikipedia search tool.
Given a question, you need to first think about the reasoning process in the mind and then provide the answer.
During thinking, you can invoke the wikipedia search tool to search for fact information about specific topics if needed.
The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags respectively,
and the search query and result are enclosed within <search> </search> and <result> </result> tags respectively.
For example, <think> This is the reasoning process. </think> <search> search query here </search> <result> search result here </result>
<think> This is the reasoning process. </think> <answer> The final answer is \\[ \\boxed{answer here} \\] </answer>.
In the last part of the answer, the final exact answer is enclosed within \\boxed{} with latex format."""

PROMPT_SEARCHR1 = """Answer the given question.
You must conduct reasoning inside <think> and </think> first every time you get new information.
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>.
You can search as many times as your want.
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""

PROMPT_STEPSEARCH = """## Background
You are a deep AI research assistant. I will give you a single-hop or multi-hop question.
You don't have to answer the question now, but you should first think about your research plan or what to search for next.
You can use search to fill in knowledge gaps.
## Response format: Your output format should be one of the following two formats: 
<think>your thinking process</think>
<answer>your answer after getting enough information</answer>
or
<think>your thinking process</think>
use <search>search keywords</search> to search for information. For example, <think> plan to search: (Q1) (Q2) (Q3) ... </think> <search> (Q1) question </search> <think> reasoning ... </think> <answer> Beijing </answer>.
The search engine will return the results contained in <information> and </information>.
Please follow the loop of think, search, information, think, search, information, and answer until the original question is finally solved.
Note: The retrieval results may not contain the answer or contain noise.
You need to tell whether there is a golden answer. If not, you need to correct the search query and search again. Question:{question}
"""

REACT_INSTRUCTION = """Solve a question answering task with interleaving Thought, Action, Observation steps.
Thought can reason about the current situation, and Action can be three types:
(1) Search[entity], which searches the exact entity on Wikipedia and returns the first paragraph if it exists. If not, it will return some similar entities to search.
(2) Lookup[keyword], which returns the next sentence containing keyword in the current passage.
(3) Finish[answer], which returns the answer and finishes the task.
Here are some examples.\n"""

PARALLEL_REACT_INSTRUCTION = """Solve a question answering task with interleaving Thought, Action, Observation steps.
At each step you may issue one or more independent Search actions in the same Action block. All searches in one block are executed in parallel, and their observations are returned together. This lets you explore several independent pieces of information at once instead of one at a time.
Action can be three types:
(1) Search[entity], which searches the corpus for the entity or phrase and returns the top passages.
(2) Lookup[keyword], which returns the next sentence containing keyword in the passages returned by the most recent Search action block.
(3) Finish[answer], which returns the final numerical answer and finishes the task.
To issue several searches, separate them with semicolons in the same Action block, for example:
Thought 1: I need the values for A, B, and C, which are independent, so I can search for them in parallel.
Action 1: Search[A]; Search[B]; Search[C]
Observation 1:
Search results for "A": ...
Search results for "B": ...
Search results for "C": ...
Do not issue more than {max_queries} searches in one Action block. If a search reveals new independent sub-questions, issue another parallel batch. When you have enough information, use Finish[answer] with a single short numerical answer.
Here are some examples.
"""

PARALLEL_REACT_EXAMPLES = """Question: What is the total number of employees of the three largest companies in the dataset?
Thought 1: I need the employee counts for the three largest companies. These are independent, so I can search for them in parallel.
Action 1: Search[largest companies by revenue]; Search[employee count of company A]; Search[employee count of company B]
Observation 1:
Search results for "largest companies by revenue": Company A has the highest revenue, followed by Company B and Company C.
Search results for "employee count of company A": Company A has 10 employees.
Search results for "employee count of company B": Company B has 20 employees.
Thought 2: The largest companies are A, B, and C. I have counts for A and B but not C, so I will search for C.
Action 2: Search[employee count of company C]
Observation 2:
Search results for "employee count of company C": Company C has 30 employees.
Thought 3: The counts are 10, 20, and 30. The total is 60.
Action 3: Finish[60]

Question: What is the average population of the three largest islands in the region?
Thought 1: I need the list of the three largest islands and their populations. The population searches are independent, so I can run them in parallel.
Action 1: Search[largest islands in the region by area]; Search[population of Island A]; Search[population of Island B]
Observation 1:
Search results for "largest islands in the region by area": The three largest islands are Island A, Island B, and Island C.
Search results for "population of Island A": Island A has a population of 120,000.
Search results for "population of Island B": Island B has a population of 80,000.
Thought 2: I still need the population of Island C, which was named in the first result.
Action 2: Search[population of Island C]
Observation 2:
Search results for "population of Island C": Island C has a population of 40,000.
Thought 3: The populations are 120,000, 80,000 and 40,000. Their average is 240,000 / 3 = 80,000.
Action 3: Finish[80000]

Question: How many of the three lakes are deeper than 100 metres?
Thought 1: I need the maximum depth of each lake. These are independent, so I can search for them in parallel.
Action 1: Search[largest lakes in the country]; Search[maximum depth of Lake A]; Search[maximum depth of Lake B]
Observation 1:
Search results for "largest lakes in the country": The largest lakes are Lake A, Lake B, and Lake C. Lake C reaches a maximum depth of 150 metres.
Search results for "maximum depth of Lake A": Lake A has a maximum depth of 120 metres.
Search results for "maximum depth of Lake B": Lake B has a maximum depth of 90 metres.
Thought 2: The first result mentions Lake C's depth. I will check the latest search results for that sentence.
Action 2: Lookup[depth]
Observation 2:
(Result 1 / 3) [largest lakes in the country] Lake C reaches a maximum depth of 150 metres.
Thought 3: That confirms Lake C. I still need Lake A's depth, so I will check the next sentence.
Action 3: Lookup[depth]
Observation 3:
(Result 2 / 3) [maximum depth of Lake A] Lake A has a maximum depth of 120 metres.
Thought 4: Lake A is 120 metres. I still need Lake B's depth.
Action 4: Lookup[depth]
Observation 4:
(Result 3 / 3) [maximum depth of Lake B] Lake B has a maximum depth of 90 metres.
Thought 5: The depths are 120, 90 and 150 metres. Those above 100 are Lake A and Lake C, so the answer is 2.
Action 5: Finish[2]

Question: What is the total length of the three longest rivers in the country?
Thought 1: I need the three longest rivers and their lengths. The searches are independent, so I can run them in parallel.
Action 1: Search[longest rivers in the country]; Search[length of River A]; Search[length of River B]
Observation 1:
Search results for "longest rivers in the country": The three longest rivers are River A, River B, and River C.
Search results for "length of River A": River A is 1,200 kilometres long.
Search results for "length of River B": No results found.
Thought 2: River B's length was not returned. I will reformulate that search and also search for River C.
Action 2: Search[River B length in kilometres]; Search[length of River C]
Observation 2:
Search results for "River B length in kilometres": River B is 900 kilometres long.
Search results for "length of River C": River C is 600 kilometres long.
Thought 3: The total is 1,200 + 900 + 600 = 2,700 kilometres.
Action 3: Finish[2700]

Question: How many of the three countries have a capital city with more than one million inhabitants?
Thought 1: I need the capital of each country. These are independent, so I can search for them in parallel.
Action 1: Search[capital of Country A]; Search[capital of Country B]; Search[capital of Country C]
Observation 1:
Search results for "capital of Country A": City A is the capital.
Search results for "capital of Country B": City B is the capital.
Search results for "capital of Country C": City C is the capital.
Thought 2: I now need the populations of City A, City B, and City C. These are independent, so I can run the three searches in parallel.
Action 2: Search[population of City A]; Search[population of City B]; Search[population of City C]
Observation 2:
Search results for "population of City A": City A has 1,500,000 inhabitants.
Search results for "population of City B": City B has 800,000 inhabitants.
Search results for "population of City C": City C has 2,200,000 inhabitants.
Thought 3: City A and City C exceed one million and City B does not, so the answer is 2.
Action 3: Finish[2]

Question: How many of the three regions have an area above 5,000 square kilometres?
Thought 1: I need the area of each region. These are independent, so I can search for them in parallel.
Action 1: Search[area of Region A]; Search[area of Region B]; Search[area of Region C]
Observation 1:
Search results for "area of Region A": Region A covers 6,200 square kilometres.
Search results for "area of Region B": Region B covers 4,800 square kilometres.
Search results for "area of Region C": Region C covers 7,500 square kilometres.
Thought 2: Regions A and C are above 5,000 square kilometres and Region B is not, so the answer is 2.
Action 2: Finish[2]

Question: How many colors does the flag of the country in which Amsterdam is located in share with the flag of the country in which Berlin is located in?
Thought 1: I need the country in which Amsterdam is located in and the the country in which Berlin is located in. I can search these in parallel.
Action 1: Search[country of Amsterdam]; Search[country of Berlin]
Observation 1:
Search results for "country of Amsterdam": The Netherlands.
Search results for "country of Berlin": Germany.
Thought 2: The countries are the Netherlands and Germany. Now I need to find the colors in their flags. These are indepedent, so I can search for them in parallel.
Action 2: Search[flag colors of the Netherlands]; Search[flag colors of Germany]
Observation 2: 
Search results for "flag colors of the Netherlands": Red, White, Blue
Search results for "flag colors of Germany": Black, Red, Yellow
Thought 3: The colors they share is Red, that is 1 color.
Action 3: Finish[1]

Question: How much more revenue in dollars did company A make compared to company B in 2024?
Thought 1: I need the revenue in 2024 for company A and company B. I can search for these in parallel.
Action 1: Search[2024 revenue of company A]; Search[2024 revenue of company B]
Observation 1:
Search results for "2024 revenue of company A": 250000 dollars.
Search results for "2024 revenue of company B": 180000 dollars.
Thought 2: Company A made 250000 dollars in revenue and Company B made 180000 dollars in revenue. The difference is 70000.
Action 2: Finish[70000]

Question: How many total speakers worldwide are there of the official languages of Belgium?
Thought 1: I need to find the official languages of Belgium.
Action 1: Search[official languages of Belgium]
Observation 1:
Search results for "official languages of Belgium": French, German, Dutch.
Thought 2: The official languages of Belgium are French, German and Dutch. I need to find the amount of speakers of each of these languages. I can search relevant pages in parallel for each language.
Action 2: Search[amount of Dutch speakers]; Search[amount of French speakers]; Search[amount of German speakers]
Observation 2:
Search results for "amount of Dutch speakers": 25 million.
Search results for "amount of German speakers": 314 million.
Search results for "amount of French speakers": 334 million.
Thought 3: Dutch has 25 million speakers, German has 314 million speakers and French has 334 million speakers. That is a total of 673 million speakers.
Action 3: Finish[673000000]


"""

SELF_ASK_PROMPT_MULTI_HOP = """Given the following question, answer it by providing follow up questions and intermediate answers. If intermediate questions are not necessarry, answer the question directly. You are provided with evidence that can help you arrive at the answer before the question.
After "So the final answer is:", please provide the final answer in short form only — not a full sentence — and do not include any extra text or explanation.
#
Context1: Xawery Żuławski: Polish-Russian War (Wojna polsko-ruska) is a 2009 Polish film directed by Xawery Żuławski based on the novel Polish-Russian War under the white-red flag by Dorota Masłowska. So the answer is Xawery Żuławski.
Context2: Xawery Żuławski: Xawery Żuławski ; National Film School in Łódź · 1995–present · Maria Strzelecka · 2.
Question: Who is the mother of the director of film Polish-Russian War (Film)?
Are follow up questions needed here: Yes.
Follow up: Who is the director of the film Polish-Russian War (Film)?
Intermediate answer: The director of the film Polish-Russian War is Xawery Żuławski.
Follow up: Who is the mother of Xawery Żuławski?
Intermediate answer: The mother of Xawery Żuławski is Małgorzata Braunek.
So the final answer is: Rick Scott Małgorzata Braunek.
#
Context1: 2003: Blind Shaft (Chinese: 盲井; pinyin: Mángjǐng) is a 2003 film about a pair of brutal con artists operating in the illegal coal mines of present-day northern China. So the answer is 2003.
Context2: December 2, 1932: Release and reception. The Mask of Fu Manchu opened in New York on December 2, 1932. The film cost a total of $338,000 and had worldwide rentals of $625,000. It had a profit of $62,000. So the answer is December 2, 1932.
Question: Which film came out first, Blind Shaft or The Mask Of Fu Manchu?
Are follow up questions needed here: Yes.
Follow up: When did Blind Shaft come out?
Intermediate answer: Blind Shaft came out in 2003.
Follow up: When did The Mask Of Fu Manchu come out?
Intermediate answer: The Mask Of Fu Manchu came out in 1932.
So the final answer is: The Mask Of Fu Manchu.
#
Context1: John V, Prince of Anhalt-Zerbst: John was the second (but eldest surviving) son of Ernest I, Prince of Anhalt-Dessau, by his wife Margarete, daughter of Henry I, Duke of Münsterberg-Oels, and granddaughter of George of Poděbrady, King of Bohemia.
Context2: 12 June 1516: Ernest I, Prince of Anhalt-Dessau (died Dessau, 12 June 1516), was a German prince of the House of Ascania and ruler of the principality of Anhalt-Dessau. So the answer is 12 June 1516.
Question: When did John V, Prince Of Anhalt-Zerbst's father die?
Are follow up questions needed here: Yes.
Follow up: Who is the father of John V, Prince Of Anhalt-Zerbst?
Intermediate answer: The father of John V, Prince Of Anhalt-Zerbst is Ernest I, Prince of Anhalt-Dessau.
Follow up: When did Ernest I, Prince of Anhalt-Dessau die?
Intermediate answer: Ernest I, Prince of Anhalt-Dessau died on 12 June 1516.
So the final answer is: 12 June 1516
#
Context1: El extraño viaje: El extraño viaje (English: The Strange Voyage) is a 1964 Spanish black drama film directed by Fernando Fernán Gómez.
Context2: Love in Pawn: Love in Pawn is a 1953 British comedy film directed by Charles Saunders and starring Bernard Braden, Barbara Kelly and Jeannie Carson.
Context3: 28 August 1921: Fernando Fernández Gómez (28 August 1921 – 21 November 2007) better known as Fernando Fernán Gómez was a Spanish actor, screenwriter, film director, theater director and member of the Royal Spanish Academy for seven years. So the answer is 28 August 1921.
Context4: Charles Saunders (director): Charles Joel Saunders (8 April 1904 – 20 April 1997) was an English film director and screenwriter who began in the industry as a film editor, and who also contributed to television.
Question: Which film has the director who was born later, El Extraño Viaje or Love In Pawn?
Are follow up questions needed here: Yes.
Follow up: Who is the director of El Extraño Viaje?
Intermediate answer: The director of El Extraño Viaje is Fernando Fernán Gómez.
Follow up: Who is the director of Love in Pawn?
Intermediate answer: The director of Love in Pawn is Charles Saunders.
Follow up: When was Fernando Fernán Gómez born?
Intermediate answer: Fernando Fernán Gómez was born on 28 August 1921.
Follow up: When was Charles Saunders (director) born?
Intermediate answer: Charles Saunders was born on 8 April 1904.
So the final answer is: El Extraño Viaje.
#
Context1: John, Count Palatine of Neumarkt: John (Johann von Pfalz-Neumarkt; 1383 – 14 March 1443) was the Count Palatine of Neumarkt from 1410 to his death. The son of Rupert III of the Palatinate, he married Catherine of Pomerania in 1407.
Context2: John, Count Palatine of Neumarkt: John (Johann von Pfalz-Neumarkt; 1383 – 14 March 1443) was the Count Palatine of Neumarkt from 1410 to his death. The son of Rupert III of the Palatinate, he married Catherine of Pomerania in 1407.
Question: Who is Catherine Of Pomerania, Countess Palatine Of Neumarkt's father-in-law?
Are follow up questions needed here: Yes.
Follow up: Who is the husband of Catherine of Pomerania, Countess Palatine of Neumarkt?
Intermediate answer: The husband of Catherine of Pomerania, Countess Palatine of Neumarkt is John, Count Palatine of Neumarkt.
Follow up: Who is the father of John, Count Palatine of Neumarkt?
Intermediate answer: The father of John, Count Palatine of Neumarkt is Rupert III of the Palatinate.
So the final answer is: Rupert III of the Palatinate.
#
Context1: Crimen a las tres: Crimen a las tres is a 1935 Argentine crime film directed and written by Luis Saslavsky. Crimen a las tres. Directed by, Luis Saslavsky.
Context2: Elio Petri: The Working Class Goes to Heaven (Italian: La classe operaia va in paradiso), released in the US as Lulu the Tool, is a 1971 political drama film directed by Elio Petri. So the answer is Elio Petri.
Context3: March 20, 1995: Luis Saslavsky (April 21, 1903 – March 20, 1995) was an Argentine film director, screenwriter and film producer, and one of the influential directors in the Cinema of Argentina of the classic era. So the answer is March 20, 1995.
Context4: Elio Petri: Final years. In 1981, Petri visited Geneva to direct Arthur Miller\'s new play The American Clock, with Marcello Mastroianni playing the lead role. Petri died of cancer on 10 November 1982. He was 53 years old.
Question: Which film has the director died first, Crimen A Las Tres or The Working Class Goes To Heaven?
Are follow up questions needed here: Yes.
Follow up: Who is the director of Crimen a las tres?
Intermediate answer: The director of Crimen a las tres is Luis Saslavsky.
Follow up: Who is the director of The Working Class Goes to Heaven?
Intermediate answer: The director of The Working Class Goes to Heaven is Elio Petri.
Follow up: When did Luis Saslavsky die?
Intermediate answer: Luis Saslavsky died on March 20, 1995.
Follow up: When did Elio Petri die?
Intermediate answer: Elio Petri died on 10 November 1982.
So the final answer is: The Working Class Goes to Heaven
#"""

def get_singleqa_search_o1_instruction(MAX_SEARCH_LIMIT):
    return (
        "You are a reasoning assistant with the ability to perform web searches to help "
        "you answer the user's question accurately. You have special tools:\n\n"
        "- To perform a search: write <|begin_search_query|> your query here <|end_search_query|>.\n"
        "Then, the system will search and analyze relevant web pages, then provide you with helpful information in the format <|begin_search_result|> ...search results... <|end_search_result|>.\n\n"
        f"You can repeat the search process multiple times if necessary. The maximum number of search attempts is limited to {MAX_SEARCH_LIMIT}.\n\n"
        "Once you have all the information you need, continue your reasoning.\n\n"
        "Example:\n"
        "Question: \"Who got the first Nobel Prize in Physics?\"\n"
        "Assistant thinking steps:\n"
        "- I need to find out who was awarded the first Nobel Prize in Physics.\n\n"
        "Assistant:\n"
        "<|begin_search_query|>first Nobel Prize in Physics winner<|end_search_query|>\n\n"
        "(System returns processed information from relevant web pages)\n\n"
        "Assistant continues reasoning with the new information...\n\n"
        "Remember:\n"
        "- Use <|begin_search_query|> to request a web search and end with <|end_search_query|>.\n"
        "- When done searching, continue your reasoning.\n\n"
    )

def get_multiqa_search_o1_instruction(MAX_SEARCH_LIMIT):
    return (
        "You are a reasoning assistant with the ability to perform web searches to help "
        "you answer the user's question accurately. You have special tools:\n\n"
        "- To perform a search: write <|begin_search_query|> your query here <|end_search_query|>.\n"
        "Then, the system will search and analyze relevant web pages, then provide you with helpful information in the format <|begin_search_result|> ...search results... <|end_search_result|>.\n\n"
        f"You can repeat the search process multiple times if necessary. The maximum number of search attempts is limited to {MAX_SEARCH_LIMIT}.\n\n"
        "Once you have all the information you need, continue your reasoning.\n\n"
        "Example:\n"
        "Question: \"Alice David is the voice of Lara Croft in a video game developed by which company?\"\n"
        "Assistant thinking steps:\n"
        "- I need to find out who voices Lara Croft in the video game.\n"
        "- Then, I need to determine which company developed that video game.\n\n"
        "Assistant:\n"
        "<|begin_search_query|>Alice David Lara Croft voice<|end_search_query|>\n\n"
        "(System returns processed information from relevant web pages)\n\n"
        "Assistant thinks: The search results indicate that Alice David is the voice of Lara Croft in a specific video game. Now, I need to find out which company developed that game.\n\n"
        "Assistant:\n"
        "<|begin_search_query|>video game developed by Alice David Lara Croft<|end_search_query|>\n\n"
        "(System returns processed information from relevant web pages)\n\n"
        "Assistant continues reasoning with the new information...\n\n"
        "Remember:\n"
        "- Use <|begin_search_query|> to request a web search and end with <|end_search_query|>.\n"
        "- When done searching, continue your reasoning.\n\n"
    )

def get_task_instruction_openqa(question, model_name=None):
    if model_name == 'qwq':
        user_prompt = (
            'Please answer the following question. '
            'You should provide your final answer in the format \\boxed{YOUR_ANSWER}.\n\n'
            f'Question:\n{question}\n'
        )
    else:
        user_prompt = (
            'Please answer the following question. You should think step by step to solve it.\n\n'
            'Provide your final answer in the format \\boxed{YOUR_ANSWER}.\n\n'
            f'Question:\n{question}\n'
        )
    return user_prompt

def get_webpage_to_reasonchain_instruction(prev_reasoning, search_query, document):
    return f"""**Task Instruction:**

You are tasked with reading and analyzing web pages based on the following inputs: **Previous Reasoning Steps**, **Current Search Query**, and **Searched Web Pages**. Your objective is to extract relevant and helpful information for **Current Search Query** from the **Searched Web Pages** and seamlessly integrate this information into the **Previous Reasoning Steps** to continue reasoning for the original question.

**Guidelines:**

1. **Analyze the Searched Web Pages:**
- Carefully review the content of each searched web page.
- Identify factual information that is relevant to the **Current Search Query** and can aid in the reasoning process for the original question.

2. **Extract Relevant Information:**
- Select the information from the Searched Web Pages that directly contributes to advancing the **Previous Reasoning Steps**.
- Ensure that the extracted information is accurate and relevant.

3. **Output Format:**
- **If the web pages provide helpful information for current search query:** Present the information beginning with `**Final Information**` as shown below.
**Final Information**

[Helpful information]

- **If the web pages do not provide any helpful information for current search query:** Output the following text.

**Final Information**

No helpful information found.

**Inputs:**
- **Previous Reasoning Steps:**  
{prev_reasoning}

- **Current Search Query:**  
{search_query}

- **Searched Web Pages:**  
{document}

Now you should analyze each web page and find helpful information based on the current search query "{search_query}" and previous reasoning steps.
"""

