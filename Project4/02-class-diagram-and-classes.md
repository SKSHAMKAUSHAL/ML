# Part 2: Complete UML Class Diagram & Class Specifications

> **Deliverables Covered:**
> 4. Complete UML Class Diagram
> 5. Detailed Explanation of Every Class

---

## 4. Complete UML Class Diagram

The diagram below uses **standard UML 2.5 notation** rendered in Mermaid `classDiagram` syntax:
- **Access Modifiers:**
  - `+` `public` (accessible everywhere)
  - `-` `private` (accessible only within the class)
  - `#` `protected` (accessible within the class and its subclasses)
  - `~` `package-private` / default (accessible within the same package)
- **Relationships:**
  - `<|--` : Inheritance / Generalization (hollow triangle points to parent)
  - `*--` : Composition (filled diamond on the owner/whole side)
  - `--` / `-->` : Simple Association / Directed Association

```mermaid
classDiagram
    direction TB

    class User {
        <<abstract>>
        #int userId
        #String name
        #String email
        #String passwordHash
        #Date createdAt
        -boolean isLoggedIn
        +login(String email, String password) boolean
        +logout() void
        +updateProfile(String name, String email) boolean
        ~validateEmailFormat(String email) boolean
    }

    class Customer {
        -String shippingAddress
        -String phoneNumber
        +register(String name, String email, String password, String address) boolean
        +browseProducts(String keyword) List~Product~
        +addToCart(Product product, int quantity) void
        +placeOrder(String paymentMethod) Order
        +viewOrderHistory() List~Order~
    }

    class Admin {
        -String adminCode
        -String department
        +addProduct(Product product) boolean
        +updateProduct(int productId, Product updatedDetails) boolean
        +deleteProduct(int productId) boolean
        +viewAllOrders() List~Order~
    }

    class Product {
        -int productId
        -String name
        -String description
        -double price
        -int stockQuantity
        -String category
        +isAvailable(int requestedQty) boolean
        +updateStock(int quantityChange) void
        +updatePrice(double newPrice) void
        +getProductDetails() String
    }

    class Cart {
        -int cartId
        -int customerId
        -double totalAmount
        -Date updatedAt
        +addItem(Product product, int quantity) void
        +updateItemQuantity(int productId, int newQuantity) void
        +removeItem(int productId) void
        +calculateTotal() double
        +clearCart() void
    }

    class CartItem {
        -int cartItemId
        -int quantity
        -double subtotal
        +calculateSubtotal() double
        +updateQuantity(int newQuantity) void
    }

    class Order {
        -int orderId
        -int customerId
        -Date orderDate
        -String status
        -double totalAmount
        -String shippingAddress
        +calculateTotal() double
        +updateStatus(String newStatus) void
        +getOrderSummary() String
    }

    class OrderItem {
        -int orderItemId
        -int quantity
        -double priceAtPurchase
        -double subtotal
        +calculateSubtotal() double
    }

    class Payment {
        -int paymentId
        -int orderId
        -double amount
        -String paymentMethod
        -String paymentStatus
        -String transactionId
        -Date paymentDate
        +processPayment() boolean
        +refundPayment() boolean
        +getPaymentReceipt() String
    }

    %% Inheritance (Generalization)
    User <|-- Customer : extends
    User <|-- Admin : extends

    %% Simple Associations
    Customer "1" -- "1" Cart : owns >
    Customer "1" -- "0..*" Order : places >
    Customer "0..*" -- "0..*" Product : browses >
    Admin "1" -- "0..*" Product : manages >
    Order "1" -- "1" Payment : paid via >

    %% Composition (Strong Ownership)
    Cart "1" *-- "0..*" CartItem : contains >
    Order "1" *-- "1..*" OrderItem : consists of >

    %% Directed Associations from Line Items to Product
    CartItem "0..*" --> "1" Product : refers to >
    OrderItem "0..*" --> "1" Product : references >
```

---

## 5. Detailed Explanation of Every Class

Below is a Java-oriented breakdown of all 9 classes, their attributes, methods, and why each design choice was made.

### 5.1 `User` (Abstract Base Class)
- **Responsibility:** Holds common identity and authentication state shared by all human users of the platform (`Customer` and `Admin`).
- **Why Abstract?** You never create a generic "User" account in an online store—every account is either a `Customer` or an `Admin`. Making `User` abstract prevents direct instantiation (`new User()`) while allowing shared code reuse.
- **Attributes:**
  - `#userId: int` — Unique identifier (primary key). `protected` (`#`) so `Customer` and `Admin` can access it directly.
  - `#name: String` — Full name of the user.
  - `#email: String` — Login identifier; must be unique.
  - `#passwordHash: String` — Stored as a cryptographic hash (never plain text in production).
  - `#createdAt: Date` — Account creation timestamp.
  - `-isLoggedIn: boolean` — `private` (`-`) internal session flag managed via `login()` and `logout()`.
- **Methods:**
  - `+login(String email, String password): boolean` — Verifies credentials and returns `true` on success.
  - `+logout(): void` — Ends the active session.
  - `+updateProfile(String name, String email): boolean` — Updates basic profile info.
  - `~validateEmailFormat(String email): boolean` — Package-private (`~`) helper used within the user/auth package.

---

### 5.2 `Customer` (Subclass of `User`)
- **Responsibility:** Represents a buyer who registers, browses products, manages a shopping cart, places orders, and checks order history.
- **Attributes:**
  - `-shippingAddress: String` — Default delivery address for orders.
  - `-phoneNumber: String` — Contact number for delivery updates.
- **Methods:**
  - `+register(String name, String email, String password, String address): boolean` — Creates a new customer account and initializes an empty `Cart`.
  - `+browseProducts(String keyword): List<Product>` — Searches/filters available products.
  - `+addToCart(Product product, int quantity): void` — Delegates adding a product to the customer's `Cart`.
  - `+placeOrder(String paymentMethod): Order` — Initiates checkout from the current `Cart`.
  - `+viewOrderHistory(): List<Order>` — Retrieves all past `Order` objects placed by this customer.

---

### 5.3 `Admin` (Subclass of `User`)
- **Responsibility:** Represents a privileged administrator who maintains the product catalog and monitors orders.
- **Attributes:**
  - `-adminCode: String` — Internal employee/admin verification code.
  - `-department: String` — E.g., `"Catalog Management"` or `"Operations"`.
- **Methods:**
  - `+addProduct(Product product): boolean` — Adds a new product to the catalog.
  - `+updateProduct(int productId, Product updatedDetails): boolean` — Updates price, stock, or description of an existing product.
  - `+deleteProduct(int productId): boolean` — Removes or deactivates a product from the catalog.
  - `+viewAllOrders(): List<Order>` — Views orders across customers for fulfillment/support.

---

### 5.4 `Product`
- **Responsibility:** Represents an item available for purchase, including its current price and inventory count.
- **Attributes:**
  - `-productId: int` — Unique product ID.
  - `-name: String` — Display title of the product.
  - `-description: String` — Detailed product info.
  - `-price: double` — Current unit selling price.
  - `-stockQuantity: int` — Available inventory count.
  - `-category: String` — Product category (e.g., `"Electronics"`, `"Books"`).
- **Methods:**
  - `+isAvailable(int requestedQty): boolean` — Returns `true` if `stockQuantity >= requestedQty` and `requestedQty > 0`.
  - `+updateStock(int quantityChange): void` — Decrements stock when an order is confirmed or increments stock on restock/refund.
  - `+updatePrice(double newPrice): void` — Updates the catalog price (validated to be `>= 0`).
  - `+getProductDetails(): String` — Returns formatted product summary.

---

### 5.5 `Cart`
- **Responsibility:** Acts as a temporary container for products a customer intends to buy before checkout.
- **Attributes:**
  - `-cartId: int` — Unique cart ID.
  - `-customerId: int` — Foreign key linking to the owning `Customer`.
  - `-totalAmount: double` — Cached sum of all `CartItem` subtotals.
  - `-updatedAt: Date` — Last modification timestamp.
- **Methods:**
  - `+addItem(Product product, int quantity): void` — Adds a new `CartItem` or increases quantity if the product is already in the cart.
  - `+updateItemQuantity(int productId, int newQuantity): void` — Updates quantity (or removes item if `newQuantity <= 0`).
  - `+removeItem(int productId): void` — Removes a `CartItem` from the cart and recalculates total.
  - `+calculateTotal(): double` — Sums `subtotal` of all `CartItem`s and updates `totalAmount`.
  - `+clearCart(): void` — Empties the cart after a successful order.

---

### 5.6 `CartItem`
- **Responsibility:** Represents one line item inside a `Cart` (links a `Product` with a chosen `quantity`).
- **Attributes:**
  - `-cartItemId: int` — Unique ID of the cart line item.
  - `-quantity: int` — Number of units selected by the customer.
  - `-subtotal: double` — Calculated as `product.price * quantity`.
- **Methods:**
  - `+calculateSubtotal(): double` — Recomputes `subtotal` using the referenced `Product`'s current price.
  - `+updateQuantity(int newQuantity): void` — Updates `quantity` and triggers `calculateSubtotal()`.

---

### 5.7 `Order`
- **Responsibility:** Represents a confirmed or attempted purchase by a `Customer`. Unlike `Cart`, an `Order` is a permanent historical record.
- **Attributes:**
  - `-orderId: int` — Unique order ID.
  - `-customerId: int` — ID of the `Customer` who placed the order.
  - `-orderDate: Date` — Timestamp when the order was created.
  - `-status: String` — Lifecycle state (`"PENDING"`, `"CONFIRMED"`, `"PAYMENT_FAILED"`, `"SHIPPED"`, `"DELIVERED"`).
  - `-totalAmount: double` — Final payable amount computed from `OrderItem`s.
  - `-shippingAddress: String` — Snapshot of delivery address at the time of purchase.
- **Methods:**
  - `+calculateTotal(): double` — Sums `subtotal` across all `OrderItem`s.
  - `+updateStatus(String newStatus): void` — Transitions order status (e.g., to `CONFIRMED` after payment).
  - `+getOrderSummary(): String` — Formats order details for display in order history.

---

### 5.8 `OrderItem`
- **Responsibility:** Represents a single purchased item inside an `Order`.
- **Why does `OrderItem` store `priceAtPurchase`?**
  If a customer buys a phone for ₹20,000 today and the admin changes the product price to ₹22,000 next week, the old order receipt **must** still show ₹20,000. Storing `priceAtPurchase` preserves historical accuracy.
- **Attributes:**
  - `-orderItemId: int` — Unique ID of the order line item.
  - `-quantity: int` — Number of units purchased.
  - `-priceAtPurchase: double` — Price snapshot copied from `Product.price` at checkout.
  - `-subtotal: double` — `quantity * priceAtPurchase`.
- **Methods:**
  - `+calculateSubtotal(): double` — Returns `quantity * priceAtPurchase`.

---

### 5.9 `Payment`
- **Responsibility:** Records payment execution, method, and status for an `Order`.
- **Attributes:**
  - `-paymentId: int` — Unique payment record ID.
  - `-orderId: int` — Associated `Order` ID.
  - `-amount: double` — Amount charged (matches `Order.totalAmount`).
  - `-paymentMethod: String` — E.g., `"CREDIT_CARD"`, `"UPI"`, `"NET_BANKING"`.
  - `-paymentStatus: String` — `"INITIATED"`, `"SUCCESS"`, `"FAILED"`, `"REFUNDED"`.
  - `-transactionId: String` — External reference ID returned by the Payment Gateway.
  - `-paymentDate: Date` — Timestamp of the transaction.
- **Methods:**
  - `+processPayment(): boolean` — Coordinates payment execution and updates `paymentStatus`.
  - `+refundPayment(): boolean` — Processes a refund if an order is cancelled.
  - `+getPaymentReceipt(): String` — Generates a human-readable payment confirmation.
