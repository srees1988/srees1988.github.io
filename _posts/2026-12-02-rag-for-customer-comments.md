---
title: 'SQL Meets RAG'
author: "Sree"
date: 2026-12-02 00:00:00
featured_image: '/images/blogs/15.rag-for-cust-comments/0. rag-for-cust-comments.jpg'
excerpt: SQL for Facts. RAG for Context.
description: "How RAG Helps Explain Customer Feedback"
tags: ["Agentic AI", "RAG", "Enterprise Analytics", "Data Science"]
categories: ["Machine Learning", "Generative AI"]
author_bio: "Sree is a Marketing Data Scientist and writer specializing in AI, analytics, and data-driven marketing."

---

<small style="margin-bottom: -10px; display: block;">
  *An excerpt from an article written by Sree, published on 'Medium'.*
  </small>
  
  
  <style>
  body {
    text-align: justify}
</style>


Text-to-SQL is incredibly useful when the answer to a question exists in structured data.

Ask:
**"What was our NPS last month?"**

and the problem is relatively straightforward.

Find the appropriate dataset, apply the correct business definitions, generate SQL, calculate the metric and return the result.

But consider a slightly different question:

**"Why were customers unhappy with their delivery experience last month?"**

The answer probably isn't sitting neatly inside a column. It might be buried across thousands or millions of customer comments.

One customer might write: "Delivery arrived much later than expected."

Another: "Had to wait almost two weeks for my washing machine."

Another: "Product was great, but communication around delivery could have been better."

Different words. Similar underlying experience.

This is where traditional SQL starts reaching its limits.

And it's where Retrieval-Augmented Generation, or RAG, becomes particularly useful.

### Structured Questions vs Unstructured Questions

Customer experience data usually contains both structured and unstructured information.

Structured data might include:

* NPS score
* Survey date
* Customer type
* Product category
* State
* Delivery lead time
* Order value
* Customer segment

SQL is excellent for analysing these fields. We can ask:

"What was NPS last month?"

"How many detractors did we have?"

"Which state experienced the largest NPS decline?"

"How did NPS differ between new and returning customers?"

These questions involve filtering, grouping, counting and aggregating structured data.

That's exactly what SQL is designed to do.

But customer comments are different.

Consider:

"What are customers complaining about?"

"Why are customers unhappy with delivery?"

"What themes are emerging among detractors?"

"Are customers mentioning communication problems?"

These aren't primarily aggregation problems.

They're **language-understanding problems.**

### Why SQL Alone Isn't Enough

We can certainly query customer comments using SQL.

For example, we could search for comments containing words such as: delivery, late, delay, driver, waiting etc.

But this approach becomes fragile very quickly.

A customer doesn't need to use the word **"delivery"** to describe a delivery problem.

They might say: "It took nearly two weeks to arrive."

Or: "Nobody told me when the washing machine was coming."

Or: "The product was fine but the wait was frustrating."

A keyword search may miss these comments entirely. The words are different. The **meaning** is similar.

That distinction is important. SQL is very good at matching explicit conditions.

RAG allows us to retrieve information based much more closely on **semantic meaning.**


### Enter Semantic Search

The foundation of a RAG system is the ability to find pieces of text that are semantically related to a question.

Instead of treating customer comments purely as strings of words, we can convert them into numerical representations called **embeddings.**

Conceptually:

![](/images/blogs/15.rag-for-cust-comments/1. rag-for-cust-comments.png)


Comments with similar meanings tend to have representations that are closer together in this vector space.

So when a user asks: **"What problems are customers experiencing with delivery?"**

we can also convert that question into an embedding.

The system can then search for customer comments that are semantically similar to the question.

Conceptually:

![](/images/blogs/15.rag-for-cust-comments/2. rag-for-cust-comments.png

This means we're searching by **meaning**, rather than simply searching for matching words.

### From Retrieval to RAG

Retrieving relevant comments is only the first part of the problem. 

Imagine the system retrieves 50 highly relevant customer comments. A business leader probably doesn't want to read all 50. They want to know:

**"What are these customers actually telling us?"**

This is where the generation part of RAG comes in. The retrieved comments become context for a large language model.

The overall flow becomes:

![](/images/blogs/15.rag-for-cust-comments/3. rag-for-cust-comments.png

Instead of asking the LLM to answer from its general knowledge, we're giving it relevant customer feedback and asking it to reason over that evidence.

That's the important idea behind **Retrieval-Augmented Generation.**


### SQL Tells Us What Happened. RAG Helps Explain Why.

This is the distinction I find most useful.

Suppose NPS falls from **82 to 76.**

SQL can help us understand:

* How much NPS changed
* When it changed
* Which customer groups declined
* Which states were affected
* Which product categories were affected
* How many promoters and detractors responded

But leadership will eventually ask: **"Why?**

That's where customer comments become valuable.

RAG might surface recurring themes such as:

* Delivery delays
* Poor delivery communication
* Installation issues
* Product availability
* Customer-service experiences

The two approaches therefore answer different kinds of questions.

**SQL tells us what happened.**

**RAG helps us understand why.** 

And that's why I don't really think about RAG as a replacement for Text-to-SQL. I think of them as complementary tools when you build an AI agent.


### The More Interesting Architecture Uses Both

Once we have both capabilities, an interesting architecture becomes possible.

Instead of forcing every question through SQL or every question through RAG, we can route the question based on its intent.

Consider three examples:

Question 1: What was NPS last month?
This is quantitative. Route it to: Text-to-SQL

Question 2: What were customers saying about delivery?
This is qualitative. Route it to: RAG

Question 3: NPS dropped last month. Which customer groups declined and what were they complaining about? Now we need both.

SQL can identify:
* where the decline occurred,
* which customer groups were affected,
* and how large the movement was.

RAG can analyse:
* what those customers said,
* which themes appeared repeatedly,
* and what experiences may help explain the movement.

The system can then bring those findings together.
Conceptually:

![](/images/blogs/15.rag-for-cust-comments/4. rag-for-cust-comments.png

This is much more powerful than treating either technology as the answer to every analytics question.

### Metadata Still Matters

Semantic similarity alone isn't enough either.
Suppose a leader asks:

**"What were detractors in Victoria saying about delivery during the last three months?"**

The system shouldn't search every customer comment ever collected. There are explicit constraints:

**NPS group:** Detractors
**State:** Victoria
**Topic:** Delivery
**Period:** Last three months

This is where metadata filtering becomes valuable.

A retrieval flow might become:

![](/images/blogs/15.rag-for-cust-comments/5. rag-for-cust-comments.png


This combines the precision of structured filtering with the flexibility of semantic search.

In practice, I find this hybrid approach much more useful than pure vector similarity alone.

### RAG Doesn't Mean "Send Everything to the LLM"

Another misconception is that analysing customer feedback with an LLM means passing millions of comments into a prompt.

That's neither practical nor desirable. RAG changes the workflow.

![](/images/blogs/15.rag-for-cust-comments/6. rag-for-cust-comments.png

This helps with:
* Context-window limitations
* Cost
* Latency
* Relevance
* Grounding

More importantly, the model is reasoning over retrieved customer evidence rather than attempting to generate an answer without supporting context.

### What About Existing Topic Classification?

RAG doesn't necessarily replace traditional NLP either.
For example, customer comments may already be classified into predefined topics such as:

* Delivery
* Product
* Pricing
* Customer service
* Installation
* Website experience

Those classifications remain extremely useful.

They can become metadata.

A question about delivery can first restrict retrieval to comments classified under the relevant topic and then perform semantic search within that subset.

This means traditional NLP, structured analytics and generative AI don't have to compete. They can work together.

### A Customer Voice Assistant

![](/images/blogs/15.rag-for-cust-comments/7. rag-for-cust-comments.png

Putting these ideas together leads to something much more useful than a simple chatbot.

Imagine a business user asking: **"Why did NPS decline last month?"**

The system could:

1. Use SQL: Calculate the NPS movement.

2. Use SQL: Identify the customer groups, states or categories where the largest declines occurred.

3. Use those findings as retrieval filters: Focus on comments from the affected cohorts.

4. Use RAG: Retrieve relevant customer feedback.

5. Use an LLM: Identify recurring themes and summarise the evidence.

6. Synthesise the result: Return the quantitative movement alongside the qualitative customer voice.

Instead of receiving: NPS declined by 6 points.

The business user receives something closer to:

**NPS declined primarily within these customer groups. Feedback from those customers shows recurring themes around delivery delays and communication, supported by relevant customer comments.**

That moves the system from simply reporting a metric toward helping people investigate what sits behind it.

### RAG Has Its Own Evaluation Challenges

Of course, introducing RAG doesn't automatically make the answer correct.

A RAG system can still:

* retrieve irrelevant comments,
* miss important themes,
* overrepresent a small group of comments,
* produce summaries that aren't supported by the retrieved evidence,
* or make a small number of complaints appear more widespread than they really are.

So evaluation needs to change again.

For a customer-feedback RAG system, I would care about areas such as:

**Retrieval relevance:** Did we retrieve comments that actually relate to the question?

**Groundedness:** Is the generated summary supported by the retrieved comments?

**Coverage:** Are important themes being captured?

**Consistency:** Do similar questions produce reasonably consistent findings?

**Evidence quality:** Can important claims be supported with representative customer feedback?

This is an interesting evaluation problem in its own right.

### Choosing the Right Tool for the Question

The broader lesson for me is that not every business question should be forced through the same AI architecture.

If the question is: "What was our NPS?" Use SQL.

If the question is: "What are customers saying?" Use RAG.

If the question is: "Why did NPS decline?" You probably need both.

A useful enterprise analytics assistant therefore shouldn't simply ask: "Which model should answer this?"

It should ask: "What kind of information does this question require?"
Structured metrics? Unstructured language? Or both?

### The Bigger Lesson

Text-to-SQL gave us a powerful way to make structured enterprise data conversational.

RAG extends that idea to unstructured information.

For customer experience analytics, that's particularly important because some of the most valuable information a customer gives us isn't a number.

It's what they actually say.
Scores tell us whether customers are happy. Metrics tell us where performance changed. But comments contain the customer voice behind those numbers. 

That leads to a simple principle I keep coming back to:
SQL tells us what happened.
RAG helps us understand why.

Together, they give us a much richer picture of the customer experience.

### About the Author

Sree is a Marketing Data Scientist and seasoned writer with over a decade of experience in data science and analytics, focusing on marketing and consumer analytics. Based in Australia, Sree is passionate about simplifying complex topics for a broad audience. His articles have appeared in esteemed outlets such as Towards Data Science, Generative AI, The Startup, and AI Advanced Journals. Learn more about his journey and work on his [portfolio - his digital home](https://srees.org/).


