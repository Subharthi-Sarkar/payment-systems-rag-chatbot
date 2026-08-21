#!/usr/bin/env python
# coding: utf-8

# In[4]:


import streamlit as st


# In[6]:


from RAG import ask_question


# In[7]:


st.set_page_config(
    page_title="Payment Systems RAG Assistant",
    page_icon="🤖"
)


# In[8]:


st.title("🤖 Payment Systems RAG Assistant")


# In[9]:


st.write(
    "Ask questions about ISO 8583, ISO 20022, EMV, "
    "RAG, embeddings and payment systems."
)


# In[10]:


question = st.text_input(
    "Ask your question:"
)


# In[11]:


if st.button("Ask"):

    if question.strip():

        with st.spinner("Searching knowledge base..."):

            answer, token_count, sources = ask_question(
                question
            )

        st.subheader("Answer")

        st.write(answer)

        st.caption(
            f"Question tokens: {token_count}"
        )

        with st.expander("Retrieved context"):

            for i, source in enumerate(sources):

                st.write(
                    f"**Source {i + 1}:**"
                )

                st.write(source)


# In[ ]:




