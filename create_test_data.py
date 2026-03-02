import os
from fpdf import FPDF


def create_pdf(filename, pages):
    """Create a PDF with the given pages of text."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for page_text in pages:
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.multi_cell(0, 10, page_text)
    filepath = os.path.join("data", "docs", filename)
    pdf.output(filepath)
    print(f"  Created: {filepath}")


def main():
    os.makedirs(os.path.join("data", "docs"), exist_ok=True)

    # DSA_BinaryTrees.pdf
    dsa_page1 = (
        "Definition of binary tree. A binary tree is a hierarchical data structure "
        "where each node has at most two children called left child and right child. "
        "Types: Full binary tree (every node has 0 or 2 children), Complete binary tree "
        "(all levels filled except possibly last), Perfect binary tree (all internal nodes "
        "have 2 children and all leaves at same level), Binary Search Tree (left child "
        "smaller, right child greater)."
    )
    dsa_page2 = (
        "Tree Traversals. Inorder traversal: visit left subtree, then root, then right "
        "subtree. Result is sorted order for BST. Preorder: root, left, right. Used for "
        "copying tree. Postorder: left, right, root. Used for deletion. Time complexity "
        "of all traversals is O(n). Example: for tree with root 4, left child 2, right "
        "child 6 - Inorder gives 2, 4, 6."
    )
    create_pdf("DSA_BinaryTrees.pdf", [dsa_page1, dsa_page2])

    # DBMS_SQLJoins.pdf
    dbms_page1 = (
        "SQL Join is used to combine rows from two or more tables based on a related "
        "column. INNER JOIN returns records with matching values in both tables. LEFT JOIN "
        "returns all records from left table and matched records from right table. RIGHT "
        "JOIN returns all records from right table and matched from left. FULL OUTER JOIN "
        "returns all records when there is a match in either table."
    )
    dbms_page2 = (
        "Example - Students table (StudentID, Name) and Courses table (StudentID, "
        "CourseName). INNER JOIN query: SELECT Students.Name, Courses.CourseName FROM "
        "Students INNER JOIN Courses ON Students.StudentID = Courses.StudentID. This "
        "returns only students who are enrolled in a course. LEFT JOIN would return all "
        "students including those not enrolled in any course."
    )
    create_pdf("DBMS_SQLJoins.pdf", [dbms_page1, dbms_page2])

    # Thermodynamics_CarnotCycle.pdf
    thermo_page1 = (
        "The Carnot Cycle is an ideal thermodynamic cycle that represents the most "
        "efficient possible heat engine operating between two temperature reservoirs. "
        "It consists of four reversible processes: 1) Isothermal expansion at T_hot, "
        "2) Adiabatic expansion, 3) Isothermal compression at T_cold, 4) Adiabatic "
        "compression. The Carnot cycle sets the upper limit on efficiency for any heat "
        "engine."
    )
    thermo_page2 = (
        "Carnot Efficiency Formula: eta = 1 - (T_cold / T_hot) where temperatures are "
        "in Kelvin. Example calculation: T_hot = 800K, T_cold = 300K. eta = 1 - (300/800) "
        "= 1 - 0.375 = 0.625 = 62.5 percent. This means the engine converts 62.5 percent "
        "of heat input into work. Carnot Theorem states that no heat engine operating "
        "between two heat reservoirs can be more efficient than a Carnot engine operating "
        "between the same reservoirs."
    )
    create_pdf("Thermodynamics_CarnotCycle.pdf", [thermo_page1, thermo_page2])

    print("Sample PDFs created successfully in data/docs/")


if __name__ == "__main__":
    main()
