3.1 Approach

My system architecture includes a first layer of elimination based on relevant filters such as address, employee count, year founded, with this layer we can filter a big chunk of data that is not even similar to user query (not SIMILAR -> not even RELEVANT). The next layer is based on a Bi-Encoder that follows a specific pattern tokenization, transformer with self-attention layers, compresing in embeddings (pooling) and then using cosine similarity. The last layer is composed of a Cross-Encoder that is basically the same as the second layer but with self-attention extended between query and every document, providing the RELEVANT output for the user.

I chose this architecture because it combines the strengths of every LAYER with minimal tradeoffs so we can output 
a result with speed, low cost, simplicity and the most important accuracy because we use a multiple layer architecture.


3.2 Tradeoffs

I optimized my solution for the best results possible with a minimal cost, a robust approach and also scalable solution for a larger database, it remains fast even on databases 100x bigger this is why i chose to include multiple layers.
As I implemented my solution I found out using just one of them is enough but is not the best so combining them also increased their upsides with minimal downsides. The only cost is the first layer that extracts some words from user query and matches them with the columns from database.

3.3 Error Analysis
As every system, it comes with weaknesses and mine is no different so my system struggle when there are no adjectives or filters(N/A columns) that i can apply in the first place to reduce the search area so I need to search through a larger database so -> less speed but the cost remains low. Another problem is with the models I choosed because they have their specific parameters and specific context window so my input is strictly dependent on this aspect (so if a company has a very large description or my query is very big my system could halucinate but as a fix i could truncate them).
Also my approach to generate relevant words similar to semantic query for the cross-encoder actually stalled my score for companies because it generates a lot of noise so i would cut it to just a few words.


3.4 Scaling
Because i choosed large models for the last two layers it could last a lot to process a 500 000 companies database, so i would change the transformers parameters such as batch_size or use smaller models only for english and make my Cross-Encoder window larger in the last layer so i can choose from more companies.
Next I would make an automation with AI agents that extend my database and improve the parameters from the model I used in the project or even train my own on specific databases so this could scale really well.

3.5 Failure Modes
My system could produce incorrect results if there are more N/A columns than ones with a certain value so I would try to have certain filters also for query, proposing a certain template that works the best for finding a relevant company for an individual user.