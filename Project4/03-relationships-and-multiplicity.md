# Part 3: Class Relationships, Aggregation vs Composition, and Multiplicity

> **Deliverables Covered:**
> 6. Explanation of Inheritance (Generalization)
> 7. Explanation of Simple Association
> 8. Explanation of Aggregation
> 9. Explanation of Composition
> 10. Multiplicity and Cardinality

---

## 6. Inheritance (Generalization)

**Relationship:** `Customer` and `Admin` inherit from `User`.

```mermaid
classDiagram
    class User {
        <<abstract>>
        #int userId
        #String name
        #String email
        #String passwordHash
        +login(String email, String password) boolean
        +logout() void
    }
    class Customer {
        -String shippingAddress
        +placeOrder(String paymentMethod) Order
    }
    class Admin {
        -String adminCode
        +addProduct(Product product) boolean
    }
    User <|-- Customer : extends
    User <|-- Admin : extends
```

### Why `Customer` and `Admin` Inherit from `User`
- Both satisfy the **"IS-A"** test:
  - A `Customer` **is a** `User`.
  - An `Admin` **is a** `User`.
- Both share identical authentication requirements (Functional Requirement 3): logging in with `email` and `passwordHash`, logging out, and updating profile details.

### What Is Inherited?
- **Inherited Attributes (`protected`):** `userId`, `name`, `email`, `passwordHash`, `createdAt`.
- **Inherited Methods (`public`):** `login()`, `logout()`, `updateProfile()`.
- **Note on `private` members:** `isLoggedIn` is `private` in `User`, so subclasses cannot access it directly—they interact with it through `login()` and `logout()`, preserving encapsulation.

### How Inheritance Reduces Code Duplication
Without `User`, we would have to write `userId`, `email`, `passwordHash`, `login()`, and `logout()` twice—once in `Customer.java` and once in `Admin.java`. If the password hashing algorithm or login validation rule changed, we would have to update two classes instead of one (**DRY Principle — Don't Repeat Yourself**).

### UML Notation
- **Solid line with a hollow triangle** pointing **toward the parent class** (`User`).
- In Java: `public class Customer extends User` and `public class Admin extends User`.

---

## 7. Simple Association

A **Simple Association** represents a structural link ("uses-a" or "interacts-with") between two independent classes. Neither class owns the other's lifecycle.

### Key Associations in Our System

| Class A | Class B | Relationship Name | Why They Are Associated | Independent Existence? |
| :--- | :--- | :--- | :--- | :--- |
| `Customer` | `Product` | `browses` | Customers search and view products in the catalog. | **Yes.** Products exist in the catalog even if zero customers browse them, and customers exist without browsing a specific product. |
| `Customer` | `Cart` | `owns` | Each customer has a shopping cart to hold items before checkout. | **Mostly Yes / 1-to-1 link.** In Java, `Customer` holds a reference to `Cart`. |
| `Customer` | `Order` | `places` | A customer places zero or more orders over time. | **Yes (for audit/records).** Even if a customer deactivates their account, historical `Order` records are retained for accounting and legal compliance. |
| `Admin` | `Product` | `manages` | Admins add, update, and delete products. | **Yes.** Products remain in the catalog regardless of which admin is logged in. |
| `Order` | `Payment` | `paid via` | Each order has an associated payment record in the simplified design. | **Yes as separate domain entities.** `Order` tracks fulfillment; `Payment` tracks financial gateway state. |
| `CartItem` / `OrderItem` | `Product` | `refers to` / `references` | Line items point to the `Product` being bought. | **Yes.** Deleting a `CartItem` or `OrderItem` must **never** delete the `Product` from the store! |

### How Objects Communicate
In Java, an association is implemented by holding an object reference or ID:
- `Customer` calls `product.getProductDetails()` when browsing.
- `Customer` calls `cart.addItem(product, qty)` when adding to cart.
- `Order` references `payment.processPayment()`.

### UML Notation
- **Solid line** between the two classes (optionally with an open arrowhead `-->` if navigation is one-way, such as `CartItem --> Product`).

---

## 8. Aggregation (Weak Ownership)

### What Is Aggregation?
**Aggregation** is a specialized **"HAS-A"** relationship representing **weak ownership** (a "whole-part" relationship where the part **can** exist independently of the whole).

- **UML Notation:** A **solid line with a hollow (unfilled) diamond** (`o--`) attached to the **whole/owner** side.

### Is Aggregation Required in Our 9-Class Design?
> **Architectural Decision: Do NOT force aggregation where simple association or composition is more accurate.**

Let's examine the candidates in our 9-class system:
1. **`Cart` & `CartItem`?** ❌ No — this is **Composition**, not aggregation, because a `CartItem` has no meaning outside a `Cart`.
2. **`Order` & `OrderItem`?** ❌ No — this is **Composition**, not aggregation, because an `OrderItem` cannot exist without an `Order`.
3. **`CartItem` & `Product`?** ❌ No — a `CartItem` does *not* "own" a `Product`; it merely *references* a `Product` (Simple Directed Association).
4. **Where WOULD Aggregation fit in an extended e-commerce system?**
   - **`Category` `o--` `Product`**: A `Category` (e.g., `"Electronics"`) groups many `Product`s. If the `"Electronics"` category is removed or reorganized, the `Product`s still exist and can be reassigned to another category.
   - **`Wishlist` `o--` `Product`**: A `Wishlist` contains `Product`s, but deleting the `Wishlist` does not delete the `Product`s from the store.

Because `Category` and `Wishlist` are outside the 9 requested classes, keeping our 9-class diagram free of forced aggregation keeps the UML model clean and architecturally honest.

---

## 9. Composition (Strong Ownership)

### What Is Composition?
**Composition** is a strict **"PART-OF"** relationship representing **strong ownership** and a **shared lifecycle**.
- The child ("part") cannot exist without the parent ("whole").
- If the parent is deleted, all its child objects are **automatically deleted (cascade delete)**.
- **UML Notation:** A **solid line with a filled (black) diamond** (`*--`) attached to the **whole/owner** side.

### Compositions in Our System

1. **`Cart` `*--` `CartItem` (`1` to `0..*`)**
   - **Why:** A `CartItem` (e.g., "2x Wireless Mouse in Cart #42") has no independent identity outside its `Cart`.
   - **Lifecycle:** `Cart` creates and manages `CartItem`s. When a `Cart` is cleared or deleted, all its `CartItem`s are destroyed.

2. **`Order` `*--` `OrderItem` (`1` to `1..*`)**
   - **Why:** An `OrderItem` (e.g., "1x Laptop @ ₹65,000 in Order #1009") is a line item of a specific `Order`. It cannot exist on its own.
   - **Lifecycle:** `Order` creates `OrderItem`s during checkout. If an `Order` is deleted/purged, its `OrderItem`s are deleted along with it.

### Real-World Comparison: Aggregation vs. Composition

| Feature | Aggregation (`o--`, Hollow Diamond) | Composition (`*--`, Filled Diamond) |
| :--- | :--- | :--- |
| **Ownership Strength** | Weak ("Has-A") | Strong ("Part-Of" / Owns) |
| **Child Lifecycle** | Independent of parent | Tied to parent (dies with parent) |
| **Sharing** | A child can belong to multiple parents | A child belongs to **only one** parent at a time |
| **Real-World Example 1** | **University & Student**: If a university closes, students still exist. | **House & Room**: If a house is demolished, its rooms cease to exist. |
| **Real-World Example 2** | **Playlist & Song**: Deleting a playlist does not delete the song files. | **Order & OrderItem**: Deleting an order deletes all its order items. |
| **Java Implementation** | Parent receives child reference via constructor/setter (dependency injection). | Parent instantiates/creates child objects internally and controls their lifecycle. |

---

## 10. Multiplicity and Cardinality

**Multiplicity** specifies how many instances of one class can be linked to one instance of another class.

| Relationship | Class A (Role) | Multiplicity A | Multiplicity B | Class B (Role) | Plain-English Meaning & Example |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `User <\|-- Customer / Admin` | `User` | — | — | `Customer` / `Admin` | Inheritance (no multiplicity on generalization). |
| `Customer -- Cart` | `Customer` (owner) | `1` | `1` | `Cart` (shoppingCart) | One customer owns exactly one active cart. |
| `Customer -- Order` | `Customer` (buyer) | `1` | `0..*` | `Order` (orders) | One customer can place zero (new user) or many orders. Each order belongs to one customer. |
| `Customer -- Product` | `Customer` (shopper) | `0..*` | `0..*` | `Product` (catalogItem) | Many customers can browse many products. |
| `Admin -- Product` | `Admin` (manager) | `1` | `0..*` | `Product` (managedItem) | One admin can manage zero or many products. |
| `Cart *-- CartItem` | `Cart` (container) | `1` | `0..*` | `CartItem` (lineItem) | One cart can be empty (`0`) or contain many (`*`) cart items. Each cart item belongs to `1` cart. |
| `Order *-- OrderItem` | `Order` (parentOrder) | `1` | `1..*` | `OrderItem` (lineItem) | One order **must** contain at least `1` order item (you cannot place an empty order). |
| `Order -- Payment` | `Order` (associatedOrder) | `1` | `1` | `Payment` (paymentRecord) | In our simplified design, one order has exactly one payment record. |
| `CartItem --> Product` | `CartItem` (cartLine) | `0..*` | `1` | `Product` (selectedProduct) | Many cart items (across different carts) can refer to `1` product. |
| `OrderItem --> Product` | `OrderItem` (orderLine) | `0..*` | `1` | `Product` (purchasedProduct) | Many order items (across different orders) can reference `1` product. |

### Quick Multiplicity Notation Guide
- `1` : Exactly one (mandatory)
- `0..1` : Zero or one (optional)
- `0..*` or `*` : Zero or more (optional many)
- `1..*` : One or more (mandatory many — at least one)
